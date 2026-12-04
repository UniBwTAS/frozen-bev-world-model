# GeoBEV seg forecaster — training run log

**Run:** `geobev_train` (SLURM job 326770, partition `a100`, full A100,
`tas-dgx-a100-1`), 2026-12-02 22:05 → 2026-12-03 18:05 (**ended at the 20 h
SLURM wall**, mid-epoch-19; see trajectory below).
**Code tag:** `8255d0421` (branch `publications/iv-geobev-eval`, PR #77) — every
job log carries this stamp; the training workdir code drop matches it.
**Workdir:** `/mnt/beegfs/ssd/lrt81/lepo/geo/work/frozen-bev-world-model`
(cluster-side symlinks into `/mnt/beegfs/ssd/lrt81/lepo/geo/`).
**Log:** `/mnt/beegfs/ssd/lrt81/lepo/logs/train_326770.log`

## Objective

Train the compact latent forecaster (~6.05 M params, 4-layer Pre-LN cell-level
Transformer + learned copy/predict gate) on the **geographically disjoint
nuScenes split** ("GeoBEV"): 3 context latents → forecast the fused BEV latent
0.5 s ahead. This is the *same* architecture and *same* minimal segmentation
objective as the paper's standard-split operating point
(`config_nuscenes_geo_seg.yaml` mirrors `config_seg_beispiel.yaml` with only
data sources, decode-checkpoint and the window filter changed):

- Loss: multiscale Smooth-L1 (full/half/quarter resolution) + channel-spread
  matching (λ_std = 1.0); cosine/mean/grad/SSIM all off.
- AdamW, lr 1e-4 (cosine schedule), batch 8, seed 42, ≤50 epochs.

## Data

| Split | Infos tokens | Extracted latents | Eligible windows (0.75 s filter) |
|---|---|---|---|
| geo-train | 27,840 | 27,840 (100 %) | **26,549** |
| geo-val | 6,223 | 6,223 (100 %) | **5,894** |
| geo-test | 6,094 | 5,185 (85 %, waves ongoing, bonus) | — |

- Latents: fused BEV latents (256×128×128, fp32) extracted with the frozen
  **geo-trained BEVFusion** (`bevfusion_gt/epoch_20.pth` by anba — the
  checkpoint behind his .512/.506 geo val/test map-mIoU rows; provenance:
  split from Lilja et al., CVPR 2024, token-level, 27,840/6,223/6,094).
- Packed as fp32 memmaps (`pack_latents.py`, pack order = dataset order, so
  pack and training cannot diverge).
- Window filter `window_max_gap_sec: 0.75` — geo-mixed scene fragments would
  otherwise form windows with 1.0–1.5 s spacing; off the 0.5 s keyframe
  protocol.

## Supervision / model selection (all on geo-val)

1. **Val loss** every epoch over all 5,894 val windows → `best_val_loss.pt`,
   early stop patience 10.
2. **Decode validation** every 3 epochs on a fixed 300-sample val subset
   (seed 42): forecast latents decoded by the frozen geo head (pure-torch
   replica, `seg_decoder_torch.py`; the geo checkpoint loads **strict=True**,
   all decoder/classifier keys match) → proxy mIoU vs. decoded real latents →
   `best_miou.pt`, plateau stop after 3 measurements without ≥0.014 gain.

Selection for the injection-based evaluation follows the paper protocol:
**decode-selected** (`best_miou.pt`).

## Trajectory (updated at completion)

| Epoch | Train loss | Val loss | Proxy mIoU | Note |
|---|---|---|---|---|
| 0 | 0.015582 | 0.015596 | 0.3823 | init measurement |
| 1 | 0.014072 | 0.014530 | — | |
| 2 | 0.013379 | 0.014333 | 0.3972 | |
| 5 | 0.012536 | 0.013550 | 0.4204 | |
| 8 | 0.012153 | 0.013203 | 0.4323 | plateau count 1/3 |
| 10 | 0.011960 | 0.012750 | — | best val loss |
| 10 | 0.011960 | 0.012750 | — | best val loss |
| 11 | 0.011871 | 0.013104 | 0.4366 | |
| 13 | 0.011679 | 0.012726 | — | best val loss (0.012726) |
| 14 | 0.011587 | 0.013228 | 0.4372 | plateau count 1/3 (ref 0.4366) |
| 17 | 0.011254 | 0.013101 | **0.4497** | **best_miou.pt — final operating point** |
| 18 | 0.011130 | 0.013075 | — | |
| 19 | (0.0108) | — | — | killed at 32 % by the 20 h SLURM wall |

Early stopping did NOT fire; the job hit the 20 h wall mid-epoch-19.
Assessment: the plateau counter was at 2/3 and the epoch-20 measurement
would most likely have been the stop; the decode-based checkpoint
selection (`best_miou.pt`, epoch 17) is independent of the wall cut and
is the operating point for the injection-based evaluation. A resume run
was considered and deliberately skipped (expected gain < 0.01 proxy,
no effect on the annotation-anchored results).

## Important context for interpreting the numbers

The proxy mIoU (forecast decoded vs. real latent decoded, 300-sample subset)
is **not comparable** to the standard-split paper values (proxy 0.6946 /
annotation 0.5898): the frozen perception stack is a *different model*
(geo-trained BEVFusion, trained on less data with a harder, geographically
disjoint split). The reportable quantity is the **forecast-vs-oracle gap on
geo-val** from the injection-based evaluation (persistence vs. forecast vs.
real-latent, all decoded by the same frozen geo head) — not the raw proxy
level. See the paper draft's GeoBEV section.

## RESULTS — injection-based annotation mIoU on geo-val (2026-12-03 evening)

SLURM job 328386 (+ resubmits 328402/328448), code tag `a2d5718b0`/`8370add73`,
forecast checkpoint `best_miou.pt` (epoch 17, proxy 0.4497). Identical eval set
for the rows below: **5,894 geo-val window targets** (4th frame of every
eligible window), each row decoded by the same frozen geo head.

| Row | map/mean/iou@max | n | note |
|---|---|---|---|
| Linear extrap. | **0.2695** | 5,894 | training-free, z_t+(z_t−z_{t−1}) from the last two context latents |
| Persistence | **0.2845** | 5,894 | last context frame as forecast |
| Forecast (ours) | **0.3093** | 5,894 | `best_miou.pt` epoch 17 |
| Real-latent oracle | **0.3433** | 5,894 | upper reference, same head |
| Oracle, full val | 0.3490 | 3,996 | cross-check row; 2,227 batches lost to the spconv cascade (below) |

Per-class iou@max (linear / persistence / forecast / oracle):

| class | lin | pers | fcst | oracle |
|---|---|---|---|---|
| drivable_area | 0.5631 | 0.5809 | 0.5986 | 0.6226 |
| ped_crossing | 0.2145 | 0.2138 | 0.2592 | 0.3098 |
| walkway | 0.3030 | 0.3220 | 0.3509 | 0.3956 |
| stop_line | 0.1510 | 0.1591 | 0.1740 | 0.1973 |
| carpark_area | 0.1783 | 0.2073 | 0.2282 | 0.2518 |
| divider | 0.2069 | 0.2239 | 0.2449 | 0.2824 |

**Linear-extrapolation row (T2, 2026-12-04):** SLURM job 329981_4 (attempt 4;
attempts 1–3 aborted by the new fail-fast mode on the known stochastic spconv
transient at batch idx=44 — restart-based isolation worked as intended),
eval code tag `e98b588dd`, latents from `make_linear_extrapolation.py`
(code tag `67b6964dc`; verified bit-exact against the spec formula
z_t+(z_t−z_{t−1}) in float32, plain variant, no clamping). Clean run:
5,894/5,894 decoded, zero failed batches, `results/linear.json`.

**Headline:** the forecast improves over persistence in every class and
recovers **42.2 %** of the persistence-to-oracle gap
((0.3093-0.2845)/(0.3433-0.2845)) under geographic shift — versus **75.9 %**
on the standard split (IV paper numbers). The quantified cost of geographic
generalization for latent forecasting through a frozen stack. The learned
forecast beats **both** non-learned references: constant-velocity
extrapolation in latent space lands 0.0150 *below* persistence (it leaves
the post-ReLU latent range where activations decay; the range-projected
max(z,0) variant, run in parallel as `linear_relu`, lands at 0.2787 and
still does not reach persistence) — under the frozen head, naive trend
extrapolation hurts more than it helps, so the forecast's gain is not a
triviality of motion extrapolation.

**Cross-check status (updated 2026-12-04):** the previously quoted
.512/.506 rows cannot be attributed to this checkpoint (per anba, the
numbers do not come from his geo benchmark) — they are dead as an
external anchor and must NOT be cited. The internally consistent
reference is our own real-latent oracle: 0.3433 on the window targets
and 0.3490 on the surviving full-val subset (n=3,996) agree within
0.006, which validates both the targets-based protocol and the
injection machinery. All rows share the same GT pipeline and threshold
sweep (the dataset's own evaluate_map).

**Cascade quirk (resolves the "stochastic" spconv picture):** the first
genuinely empty-voxel lidar sample (scene-start tokens exist only outside the
window-target set) poisons the CUDA context; subsequent unrelated samples
then fail with spurious `N=0` at a high rate (~26 %). Rows over the window
targets never hit a genuine empty sample -> zero failures; the full-val row
did -> cascade. This also explains the multi-wave convergence during
extraction (cascades, not per-sample coin flips). Lesson: treat any run that
saw one N=0 as suspect; prefer restart-based isolation over in-process
try/except for spconv errors (current driver logs them; consider chunked
restart runs for future full-set evals).

## Known quirks / lessons from this run (2026-12-02/03)

1. spconv `N=0` aborts during latent extraction are **stochastic**
   (worker-seeded near-empty lidar subsampling), not deterministic —
   retry waves heal them; train/val converged to 100 %.
2. The checkpoint only runs on the **mmcv fp16-wrapped path**
   (`wrap_fp16_model` before `load_checkpoint`).
3. Epochs are **IO-bound** (data% ≈ 90; fp32 memmap pack over BeeGFS,
   4 workers; ~45–55 min/epoch). Follow-up runs: fp16 pack + more workers
   ≈ 2× faster. Accepted for this run.
4. The geo checkout's vanilla seg head calls `torch.meshgrid(..., indexing=)`
   (torch ≥1.10) — irrelevant for training (pure-torch decoder used), but
   the injection-based evaluation needs anba's eval env or the documented
   one-line shim (eval/README.md, quirk #3).
