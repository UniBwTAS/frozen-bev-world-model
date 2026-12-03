# SPDX-FileCopyrightText: 2026 Leon Pohl
#
# SPDX-License-Identifier: MIT
"""
patch_bevfusion.py -- apply the latent save/inject hooks to a BEVFusion
checkout (GeoBEV evaluation)
=========================================================================

Idempotent. Performs exactly two changes in a BEVFusion checkout
(the mit-han-lab-style repo with vendored mmdet3d, as used for the
GeoBEV split training):

1. Copies eval/geobev/latent_saver.py (LATENT_OUT_DIR variant) into the
   checkout root (next to tools/).
2. Inserts the save/load hook into
   mmdet3d/models/fusion_models/bevfusion.py, in ``forward_single``
   directly after the fuser and before the decoder backbone --
   the identical insertion point documented in
   bevfusion_patch/README.md (validated on the original BEVFusion and
   reused here for the geo-split checkpoint).

The hook is controlled via environment variables and is a no-op when
they are unset (SAVE_BEV_LATENTS=0 / LOAD_BEV_LATENTS=0), so the patched
checkout behaves identically to the original for all other uses.

Usage:
    python patch_bevfusion.py --checkout /path/to/bevfusion-geo
    python patch_bevfusion.py --checkout ... --undo   # restore original
"""

import argparse
import shutil
import sys
from pathlib import Path

HOOK_MARKER = "# ---- GeoBEV latent save/inject hook (patch_bevfusion.py) ----"

ANCHOR = """\
        if self.fuser is not None:
            x = self.fuser(features)
        else:
            assert len(features) == 1, features
            x = features[0]
"""

HOOK = """\
        # ---- GeoBEV latent save/inject hook (patch_bevfusion.py) ----
        import os as _os
        import sys as _sys
        import pathlib as _pl
        if not self.training:
            if _os.environ.get("SAVE_BEV_LATENTS", "0") == "1":
                _root = str(_pl.Path(__file__).resolve().parents[3])
                if _root not in _sys.path:
                    _sys.path.insert(0, _root)
                from latent_saver import save_latent
                save_latent(x, metas)
            if _os.environ.get("LOAD_BEV_LATENTS", "0") == "1":
                import numpy as _np
                _dir = _os.environ.get("LATENT_LOAD_DIR", "/output/latents_in")
                _toks = []
                if isinstance(metas, (list, tuple)):
                    for _m in metas:
                        _m0 = _m if not hasattr(_m, "data") else _m.data
                        if hasattr(_m0, "get"):
                            _toks.append(_m0.get("sample_idx", None) or _m0.get("token", None))
                _arrs = []
                for t in _toks:
                    _a = _np.load(_os.path.join(_dir, "bev_latent_{}.npy".format(t))).astype("float32")
                    if _a.ndim == 4 and _a.shape[0] == 1:
                        _a = _a[0]  # extraction saved latents with their batch dim
                    _arrs.append(_a)
                _t = torch.from_numpy(_np.stack(_arrs)).to(x.device)
                if _t.ndim == 3:
                    _t = _t.unsqueeze(0)
                _t = _t.to(dtype=x.dtype)
                assert _t.shape == x.shape, \\
                    "latent_injection: shape {} != fuser {}".format(
                        tuple(_t.shape), tuple(x.shape))
                x = _t
        # ---- end GeoBEV hook ----
"""


MESHGRID_FIX_FROM = '        u, v = torch.meshgrid(coords, indexing="ij")'
MESHGRID_FIX_TO = (
    '        # torch-1.9 compat (GeoBEV patch): torch.meshgrid defaults to "ij"\n'
    "        # in torch 1.9; the explicit kwarg needs torch >= 1.10.\n"
    "        u, v = torch.meshgrid(coords)"
)
MESHGRID_TARGET = "mmdet3d/models/heads/segm/vanilla.py"


def patch(checkout: Path) -> int:
    saver_dst = checkout / "latent_saver.py"
    saver_src = Path(__file__).resolve().parent / "latent_saver.py"
    shutil.copy2(saver_src, saver_dst)
    print(f"[ok] latent_saver.py -> {saver_dst}")

    # torch-1.9 compat shim in the vanilla seg head (idempotent)
    mg = checkout / MESHGRID_TARGET
    mg_src = mg.read_text()
    if MESHGRID_FIX_FROM in mg_src:
        mg_backup = mg.with_suffix(".py.bak-geobev")
        if not mg_backup.exists():
            shutil.copy2(mg, mg_backup)
        mg.write_text(mg_src.replace(MESHGRID_FIX_FROM, MESHGRID_FIX_TO, 1))
        print(f"[ok] torch-1.9 meshgrid shim applied to {mg}")
    else:
        print("[ok] meshgrid shim already present or not needed")

    target = checkout / "mmdet3d" / "models" / "fusion_models" / "bevfusion.py"
    src = target.read_text()

    if HOOK_MARKER in src:
        print("[ok] hook already present -- nothing to do")
        return 0

    if ANCHOR not in src:
        print(
            "[error] fuser anchor not found in bevfusion.py -- the checkout "
            "layout differs from the expected mit-han-lab-style BEVFusion. "
            "Inspect forward_single and adapt the ANCHOR in this script."
        )
        return 1

    backup = target.with_suffix(".py.bak-geobev")
    shutil.copy2(target, backup)
    src = src.replace(ANCHOR, ANCHOR + HOOK, 1)
    target.write_text(src)
    print(f"[ok] hook inserted into {target} (backup: {backup})")
    return 0


def undo(checkout: Path) -> int:
    for rel in ("mmdet3d/models/fusion_models/bevfusion.py", MESHGRID_TARGET):
        target = checkout / rel
        backup = target.with_suffix(".py.bak-geobev")
        if backup.exists():
            shutil.copy2(backup, target)
            backup.unlink()
            print(f"[ok] restored {target} from backup")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkout", required=True, help="BEVFusion checkout root")
    ap.add_argument("--undo", action="store_true", help="restore the backup")
    args = ap.parse_args()
    checkout = Path(args.checkout)
    if not (checkout / "mmdet3d").is_dir():
        print(f"[error] {checkout} does not look like a BEVFusion checkout")
        return 1
    return undo(checkout) if args.undo else patch(checkout)


if __name__ == "__main__":
    sys.exit(main())
