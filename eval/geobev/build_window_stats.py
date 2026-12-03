# SPDX-FileCopyrightText: 2026 Leon Pohl
#
# SPDX-License-Identifier: MIT
"""
build_window_stats.py -- GeoBEV split sanity + window eligibility stats
=========================================================================

Reproduces the split statistics quoted in the paper from the geo split
definition (geo_split.json, see eval/geobev/splits/). Reports:

* token and scene counts per geo split, scene purity (920/1000 pure;
  the 80 geo-mixed scenes are exactly the 'scenes_cut' in G0.json and
  are excluded from window formation),
* eligible 4-frame windows (3 context + 1 target, ~0.5 s keyframe
  spacing) per split,
* the original-split contamination of each geo split (why evaluating a
  predictor trained on the original nuScenes train split on geo-val
  remains leaked: ~68% of geo-val tokens were in the original train).

Usage:
    python build_window_stats.py --geo-split geo_split.json [--out stats.json]
"""

import argparse
import collections
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--geo-split", required=True, help="geo_split.json (token -> record)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = json.loads(Path(args.geo_split).read_text())

    scene_geo = collections.defaultdict(set)
    by_scene = collections.defaultdict(list)
    for tok, rec in d.items():
        scene_geo[rec["scene"]].add(rec["geo"])
        by_scene[rec["scene"]].append((rec["ts"], tok))

    pure = sum(1 for g in scene_geo.values() if len(g) == 1)
    mixed = sum(1 for g in scene_geo.values() if len(g) > 1)

    win = {s: 0 for s in ("train", "val", "test")}
    tok = collections.Counter(rec["geo"] for rec in d.values())
    scenes_pure = {s: 0 for s in win}
    cross = {s: collections.Counter() for s in win}
    for scene, items in by_scene.items():
        if len(scene_geo[scene]) != 1:
            continue
        split = next(iter(scene_geo[scene]))
        scenes_pure[split] += 1
        items.sort()
        for i in range(3, len(items)):
            dt = (items[i - 2][0] - items[i - 3][0], items[i - 1][0] - items[i - 2][0], items[i][0] - items[i - 1][0])
            if all(4e5 < t < 6e5 for t in dt):  # ~0.5 s spacing in ms
                win[split] += 1
    for rec in d.values():
        cross[rec["geo"]][rec["orig"]] += 1

    stats = {
        "scenes_total": len(scene_geo),
        "scenes_geo_pure": pure,
        "scenes_geo_mixed": mixed,
        "tokens": dict(tok),
        "pure_scenes": scenes_pure,
        "windows_4frame": win,
        "geo_vs_orig": {s: dict(c) for s, c in cross.items()},
    }
    print(json.dumps(stats, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
