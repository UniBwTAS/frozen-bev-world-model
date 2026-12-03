# SPDX-FileCopyrightText: 2026 Leon Pohl
#
# SPDX-License-Identifier: MIT
"""
make_injection_sets.py -- build the three injection sets for the GeoBEV
paper table (oracle / persistence / forecast)
=========================================================================

Runs in the frozen-bev-world-model workdir (needs bev_dataset.py; CPU only,
no latents are loaded). Uses the SAME BEVLatentDataset window definition as
training (same pkl, same window_max_gap_sec) so the evaluated window set is
identical to the one the forecaster was trained/selected on.

Outputs (under --out-root):
  targets/ nuscenes_infos_geo_<split>_targets.pkl   -- infos of window target
           frames (the eval set; 4th frame of each eligible window)
  oracle/    bev_latent_<target>.npy -> symlink to the target's REAL latent
  persistence/ bev_latent_<target>.npy -> symlink to the LAST CONTEXT frame's
             real latent (the persistence forecast z_t as prediction for
             z_{t+1})
  forecast/  populated separately by link_forecast_dir() once inference.py
             has written pred_<token>.npy (--link-forecast <pred dir>)

Usage:
  python make_injection_sets.py --config eval/configs/config_nuscenes_geo_seg.yaml \
      --split val --out-root /mnt/.../geo/inject/val
  python make_injection_sets.py ... --link-forecast predictions/seg_geo_minimal
"""

import argparse
import pickle
import sys
from pathlib import Path

# repo modules: this script lives in <workdir>/eval/geobev/ -- make the
# frozen-bev-world-model root importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bev_dataset import BEVDatasetConfig, BEVLatentDataset
import yaml


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="config_nuscenes_geo_seg.yaml")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--link-forecast", default=None,
                    help="after inference.py: link pred_<token>.npy into forecast/")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    data = cfg["data"]

    pkl_path = next(s["pkl_path"] for s in data[f"{args.split}_sources"])
    latent_dir = next(s["latent_dir"] for s in data[f"{args.split}_sources"])
    gap = data.get("window_max_gap_sec")
    # The pkl/latent paths in the config are relative to the workdir; resolve
    # them so the symlinks we write below are absolute (relative link targets
    # would break from the symlink's own location).
    pkl_path = str(Path(pkl_path).resolve())
    latent_dir = str(Path(latent_dir).resolve())

    ds_cfg = BEVDatasetConfig(
        sources=[(pkl_path, latent_dir)],
        n_input_frames=cfg["model"]["n_frames"],
        window_max_gap_sec=gap,
    )
    ds = BEVLatentDataset(ds_cfg)
    print(f"[sets] {len(ds._windows)} windows from {pkl_path}")

    out = Path(args.out_root)
    for sub in ("targets", "oracle", "persistence"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # 1. targets pkl + oracle/persistence symlinks
    with open(pkl_path, "rb") as f:
        data_pk = pickle.load(f)
    by_token = {i["token"]: i for i in data_pk["infos"]}

    n_target, n_persist, n_oracle = 0, 0, 0
    seen = set()
    target_infos = []
    for win in ds._windows:
        tgt_tok = win[-1]["token"]
        if tgt_tok in seen:
            # A token can be the target of exactly one window by construction
            # (target = t+1 given its 3 predecessors); guard anyway.
            print(f"[warn] duplicate window target {tgt_tok}; keeping first")
            continue
        seen.add(tgt_tok)
        target_infos.append(by_token[tgt_tok])
        n_target += 1

        # oracle: the target's own real latent
        src = Path(latent_dir) / f"bev_latent_{tgt_tok}.npy"
        dst = out / "oracle" / f"bev_latent_{tgt_tok}.npy"
        if not dst.exists():
            dst.symlink_to(src)
        n_oracle += 1

        # persistence: the LAST context frame's real latent
        last_ctx = win[-2]["token"]
        src = Path(latent_dir) / f"bev_latent_{last_ctx}.npy"
        dst = out / "persistence" / f"bev_latent_{tgt_tok}.npy"
        if not dst.exists():
            dst.symlink_to(src)
        n_persist += 1

    targets_pkl = out / "targets" / f"nuscenes_infos_geo_{args.split}_targets.pkl"
    chunk = {k: v for k, v in data_pk.items() if k != "infos"}
    chunk["infos"] = target_infos
    with open(targets_pkl, "wb") as f:
        pickle.dump(chunk, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[sets] targets pkl: {n_target} infos -> {targets_pkl}")
    print(f"[sets] oracle symlinks: {n_oracle}, persistence symlinks: {n_persist}")

    # 2. forecast links (separate step, after inference.py)
    if args.link_forecast:
        pred_dir = Path(args.link_forecast)
        fdir = out / "forecast"
        fdir.mkdir(parents=True, exist_ok=True)
        n = 0
        for tok in seen:
            pred = pred_dir / f"pred_{tok}.npy"
            dst = fdir / f"bev_latent_{tok}.npy"
            if not pred.exists():
                print(f"[error] missing forecast {pred}")
                return 4
            if not dst.exists():
                dst.symlink_to(pred)
            n += 1
        print(f"[sets] forecast symlinks: {n}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
