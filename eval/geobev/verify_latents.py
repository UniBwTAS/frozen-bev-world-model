# SPDX-FileCopyrightText: 2026 Leon Pohl
#
# SPDX-License-Identifier: MIT
"""
verify_latents.py -- extraction smoke test / gap report
=========================================================================

Checks a latent directory produced by extract_driver.py:

* count of bev_latent_<token>.npy files (and 'unknown' token failures),
* shape and dtype of a sample of files (expected seg: [256,128,128]),
* finite values (no NaN/Inf) and basic statistics,
* --against a token list: which tokens are missing (gap report).

Usage:
    python verify_latents.py --dir latents/seg/geo/train
    python verify_latents.py --dir ... --tokens geo_train_tokens.txt
    python verify_latents.py --dir ... --expected-shape 256,128,128
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--expected-shape", default="1,256,128,128",
                    help="expected latent shape incl. batch dim (saver output)")
    ap.add_argument("--tokens", default=None, help="token list txt for gap report")
    ap.add_argument("--sample", type=int, default=8, help="how many files to load & inspect")
    args = ap.parse_args()

    d = Path(args.dir)
    files = sorted(d.glob("bev_latent_*.npy"))
    unknown = [f for f in files if "unknown" in f.name]
    shape = tuple(int(x) for x in args.expected_shape.split(","))

    print(f"files: {len(files)}  (unknown-token failures: {len(unknown)})")
    if not files:
        print("[verify] NO LATENTS FOUND")
        return 1

    ok = True
    for f in files[: args.sample]:
        arr = np.load(f)
        good = arr.shape == shape and np.isfinite(arr).all()
        ok = ok and good
        print(
            f"  {f.name}: shape={arr.shape} dtype={arr.dtype} "
            f"min={arr.min():.4f} max={arr.max():.4f} mean={arr.mean():.4f} "
            f"finite={np.isfinite(arr).all()} {'OK' if good else 'MISMATCH'}"
        )

    if args.tokens:
        want = set(Path(args.tokens).read_text().split())
        have = {f.stem.replace("bev_latent_", "") for f in files}
        missing = sorted(want - have)
        print(f"tokens wanted: {len(want)}, extracted: {len(have & want)}, missing: {len(missing)}")
        if missing:
            for t in missing[:20]:
                print(f"  missing: {t}")
            if len(missing) > 20:
                print(f"  ... and {len(missing) - 20} more")

    print("[verify] " + ("OK" if ok and not unknown else "PROBLEMS FOUND"))
    return 0 if ok and not unknown else 1


if __name__ == "__main__":
    sys.exit(main())
