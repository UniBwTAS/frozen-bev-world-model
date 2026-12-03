# SPDX-FileCopyrightText: 2026 Leon Pohl
#
# SPDX-License-Identifier: MIT
"""
make_infos_chunks.py -- split a geo infos pkl into chunk pkls
=========================================================================

The GeoBEV latent extraction runs as a SLURM job array; each array task
processes one chunk infos pkl with extract_driver.py. Chunks are
contiguous slices of the infos list (the downstream BEVLatentDataset
re-sorts by timestamp anyway, so ordering does not matter downstream --
contiguity only keeps files on disk grouped).

All top-level pkl keys (e.g. 'metadata') are preserved.

Usage:
    python make_infos_chunks.py --infos nuscenes_infos_geo_train.pkl \\
        --chunks 16 --out-dir chunks/
    # -> chunks/geo_train_chunk00.pkl ... _chunk15.pkl + manifest.json
"""

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--infos", required=True)
    ap.add_argument("--chunks", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default=None, help="chunk filename prefix (default: input stem)")
    args = ap.parse_args()

    src = Path(args.infos)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or src.stem

    with open(src, "rb") as f:
        data = pickle.load(f)

    infos = data["infos"]
    n = len(infos)
    per = math.ceil(n / args.chunks)
    manifest = {"source": str(src), "n_infos": n, "chunks": args.chunks, "created": time.time(), "files": []}

    for i in range(args.chunks):
        lo, hi = i * per, min((i + 1) * per, n)
        if lo >= n:
            break
        chunk = {k: v for k, v in data.items() if k != "infos"}
        chunk["infos"] = infos[lo:hi]
        out = out_dir / f"{prefix}_chunk{i:02d}.pkl"
        with open(out, "wb") as f:
            pickle.dump(chunk, f, protocol=pickle.HIGHEST_PROTOCOL)
        manifest["files"].append({"file": out.name, "lo": lo, "hi": hi, "n": hi - lo})
        print(f"[ok] {out.name}: infos[{lo}:{hi}] ({hi - lo})")

    with open(out_dir / f"{prefix}_manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[done] {len(manifest['files'])} chunks + manifest in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
