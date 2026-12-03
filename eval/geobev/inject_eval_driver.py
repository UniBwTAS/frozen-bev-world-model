# SPDX-FileCopyrightText: 2026 Leon Pohl
#
# SPDX-License-Identifier: MIT
"""
inject_eval_driver.py -- annotation-anchored evaluation of injected latents
=========================================================================

The measurement machine for the GeoBEV paper table: replaces the fuser
output with a loaded latent (real / persistence / forecast) and lets the
frozen geo BEVFusion + its seg head decode + score against nuScenes GT
(map mIoU via the dataset's own evaluate_map -- the identical metric
behind the .512/.506 reference rows).

Single-process, torchpack-free (same config loading as
extract_driver.py), fp16-wrapped exactly like the checkpoint's native
protocol. Requires the patched BEVFusion checkout (batch-capable
injection hook + torch-1.9 meshgrid shim -- patch_bevfusion.py).

Usage (from the patched BEVFusion checkout root):
    python inject_eval_driver.py \\
        --config <resolved geo config yaml> \\
        --checkpoint <geo epoch_20.pth> \\
        --infos <(targets) infos pkl> \\
        --latent-dir <dir with bev_latent_<token>.npy to inject> \\
        --out-json <metrics json path> [--batch 4] [--workers 6]
"""

import argparse
import json
import os
import sys
import time


def main() -> int:
    # The driver MUST run from the patched BEVFusion checkout root.
    checkout = os.getcwd()
    if not (os.path.isdir(os.path.join(checkout, "mmdet3d")) and os.path.isdir(os.path.join(checkout, "tools"))):
        print("[error] run this from the BEVFusion checkout root (cwd must contain mmdet3d/ and tools/)")
        return 2
    sys.path.insert(0, checkout)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--infos", required=True, help="infos pkl to evaluate")
    ap.add_argument("--latent-dir", required=True, help="dir with bev_latent_<token>.npy to inject")
    ap.add_argument("--out-json", required=True, help="where to write the metrics json")
    ap.add_argument("--batch", type=int, default=1, help="samples per forward (batch-capable hook)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    os.environ["LOAD_BEV_LATENTS"] = "1"
    os.environ["LATENT_LOAD_DIR"] = args.latent_dir
    os.environ["GEOBEV_SKIP_HEADS"] = "0"
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)

    import torch  # noqa: F401
    import yaml
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model
    from mmdet3d.utils import recursive_eval

    with open(args.config) as f:
        raw = yaml.safe_load(f)
    cfg = Config(recursive_eval(raw), filename=args.config)

    if isinstance(cfg.data.test, list):
        print("[error] list-style data.test is not supported by this driver")
        return 1

    cfg.merge_from_dict({"data": {"test": {"ann_file": args.infos}}})
    cfg.data.test.test_mode = True
    cfg.data.test.pop("samples_per_gpu", 1)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None

    dataset = build_dataset(cfg.data.test)

    # Pre-flight: every info's token must have an injectable latent.
    missing = []
    for info in dataset.data_infos:
        tok = info.get("token", None)
        if tok and not os.path.exists(os.path.join(args.latent_dir, f"bev_latent_{tok}.npy")):
            missing.append(tok)
    if missing:
        print(f"[error] {len(missing)} tokens have no latent in {args.latent_dir}; "
              f"first few: {missing[:5]}")
        return 3

    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=args.batch,
        workers_per_gpu=args.workers,
        dist=False,
        shuffle=False,
    )

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    results = []
    n_fail = 0
    fail_path = os.path.join(os.path.dirname(os.path.abspath(args.out_json)),
                             os.path.basename(args.latent_dir.rstrip("/")) + "_failures.txt")
    t0 = time.time()
    with torch.no_grad():
        for i, data in enumerate(data_loader):
            try:
                out = model(return_loss=False, rescale=True, **data)
                results.extend(out)
            except Exception as e:  # noqa: BLE001
                # Stochastic spconv N=0 aborts (near-empty lidar subsampling,
                # same known transient as in the extraction driver) must not
                # kill a 1-hour run: log, skip, continue. n_samples in the
                # metrics json documents the effective eval size.
                n_fail += 1
                with open(fail_path, "a") as f:
                    f.write(f"batch={i}\t{type(e).__name__}\t{str(e)[:160]}\n")
                print(f"[driver] BATCH_FAILED idx={i} {type(e).__name__}: "
                      f"{str(e)[:100]}", flush=True)
            if (i + 1) % 200 == 0:
                dt = time.time() - t0
                print(f"[driver] {(i + 1) * args.batch}/{len(dataset)} "
                      f"({(i + 1) * args.batch / dt:.2f}/s, failed={n_fail})",
                      flush=True)

    metrics = dataset.evaluate(results, metric="map")
    print(json.dumps(metrics, indent=1, sort_keys=True))

    summary = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "infos": args.infos,
        "latent_dir": args.latent_dir,
        "n_samples": len(results),
        "n_batches_failed": n_fail,
        "batch": args.batch,
        "elapsed_sec": round(time.time() - t0, 1),
        "metrics": metrics,
    }
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    print(f"[inject_eval_driver] wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
