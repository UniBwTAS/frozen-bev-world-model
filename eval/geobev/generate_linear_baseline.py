# SPDX-FileCopyrightText: 2026 Leon Pohl
#
# SPDX-License-Identifier: MIT
"""
generate_linear_baseline.py -- training-free linear-extrapolation baseline
=========================================================================

Fourth reference row for the GeoBEV injection table (`linear`): for every
eval window [f1, f2, f3, f4] (the SAME BEVLatentDataset window definition
as training and make_injection_sets.py -- same pkl, same
window_max_gap_sec), extrapolate the last two context latents linearly,

    z_hat = z_t + (z_t - z_{t-1})          with z_t = latent(f3), z_{t-1} = latent(f2)

and write it as bev_latent_<target_token>.npy (float32, raw scale, the
same convention as the extracted latents) into --out-dir. The directory is
then consumed by the `linear` case (array task 4) of geobev_inject.sbatch:
the frozen geo head decodes z_hat exactly like the persistence / forecast
/ oracle rows, so the row is directly comparable inside our own pipeline.

CPU only; runs on the cluster head (no GPU, no torch). Idempotent per
target token: existing outputs are skipped, so a re-run fills gaps.

Usage (from the frozen-bev-world-model workdir so relative config paths
resolve):
  python eval/geobev/generate_linear_baseline.py \
      --config eval/configs/config_nuscenes_geo_seg.yaml \
      --split val --out-dir /mnt/.../geo/inject/val/linear
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# repo modules: this script lives in <workdir>/eval/geobev/ -- make the
# frozen-bev-world-model root importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bev_dataset import BEVDatasetConfig, BEVLatentDataset
import yaml


def _code_tag() -> str:
    """Provenance: the lepo-mono commit this script belongs to."""
    tag = os.environ.get("GEOBEV_CODE_TAG")
    if tag:
        return tag
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 -- workdir drops (git archive) carry no .git
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="config_nuscenes_geo_seg.yaml")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"],
                    help="only val is needed for the paper table")
    ap.add_argument("--out-dir", required=True,
                    help="injection dir for the linear row (bev_latent_<target>.npy)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    data = cfg["data"]

    pkl_path = next(s["pkl_path"] for s in data[f"{args.split}_sources"])
    latent_dir = next(s["latent_dir"] for s in data[f"{args.split}_sources"])
    gap = data.get("window_max_gap_sec")
    # The pkl/latent paths in the config are relative to the workdir; resolve
    # them so every file we touch below is addressed absolutely.
    pkl_path = str(Path(pkl_path).resolve())
    latent_dir = str(Path(latent_dir).resolve())

    ds_cfg = BEVDatasetConfig(
        sources=[(pkl_path, latent_dir)],
        n_input_frames=cfg["model"]["n_frames"],
        window_max_gap_sec=gap,
    )
    ds = BEVLatentDataset(ds_cfg)
    print(f"[linear] {len(ds._windows)} windows from {pkl_path}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _load(path: Path) -> np.ndarray:
        arr = np.load(path).astype("float32")
        # Extraction saved latents with a (1,C,H,W) batch dim.
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        return arr

    n_written, n_skipped, n_missing = 0, 0, 0
    seen = set()
    t0 = time.time()
    for wi, win in enumerate(ds._windows):
        tgt_tok = win[-1]["token"]
        if tgt_tok in seen:
            # A token can be the target of exactly one window by construction
            # (target = t+1 given its 3 predecessors); guard anyway.
            print(f"[warn] duplicate window target {tgt_tok}; keeping first")
            continue
        seen.add(tgt_tok)

        dst = out / f"bev_latent_{tgt_tok}.npy"
        if dst.exists():
            n_skipped += 1
            continue

        # z_t = last context frame (f3), z_{t-1} = second-to-last (f2)
        p_t = Path(latent_dir) / f"bev_latent_{win[-2]['token']}.npy"
        p_prev = Path(latent_dir) / f"bev_latent_{win[-3]['token']}.npy"
        if not (p_t.exists() and p_prev.exists()):
            print(f"[error] missing context latent for target {tgt_tok}: "
                  f"{p_prev.name} / {p_t.name}")
            n_missing += 1
            continue

        z_t = _load(p_t)
        z_prev = _load(p_prev)
        z_hat = z_t + (z_t - z_prev)
        np.save(dst, z_hat.astype("float32"))
        n_written += 1

        if (wi + 1) % 500 == 0:
            dt = time.time() - t0
            print(f"[linear] {wi + 1}/{len(ds._windows)} windows "
                  f"({(wi + 1) / dt:.1f}/s, written={n_written}, "
                  f"skipped={n_skipped})", flush=True)

    manifest = {
        "baseline": "linear_extrapolation",
        "formula": "z_hat = z_t + (z_t - z_{t-1}) from the last two context latents",
        "split": args.split,
        "config": str(Path(args.config).resolve()),
        "latent_dir": latent_dir,
        "out_dir": str(out.resolve()),
        "n_windows": len(ds._windows),
        "n_written": n_written,
        "n_skipped_existing": n_skipped,
        "n_missing": n_missing,
        "dtype": "float32",
        "geobev_code_tag": _code_tag(),
    }
    with open(out / "manifest_linear.json", "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(f"[linear] wrote {n_written} latents (skipped {n_skipped}, "
          f"missing {n_missing}) -> {out}")
    print(f"[linear] manifest: {out / 'manifest_linear.json'}")
    return 0 if (n_written + n_skipped) == len(ds._windows) and n_missing == 0 else 4


if __name__ == "__main__":
    sys.exit(main())
