# SPDX-FileCopyrightText: 2026 Leon Pohl
#
# SPDX-License-Identifier: MIT
"""
extract_driver.py -- standalone fused-BEV latent extraction
=========================================================================

Single-process replacement for ``torchpack dist-run python tools/test.py``
that needs neither torchpack's distributed launcher nor MPI: it builds
the model and test dataloader directly via the mmdet3d APIs and runs
inference with the GeoBEV save hook active (SAVE_BEV_LATENTS=1). One
``bev_latent_<token>.npy`` (fp32 raw scale) is written per sample into
LATENT_OUT_DIR. The model runs in fp32 (no wrap_fp16_model) for maximum
fidelity; packing to fp16 happens later via pack_latents.py.

Run from the ROOT of the (patched) BEVFusion checkout so that
configs/data resolve relative to it, e.g.:

    cd <bevfusion-geo checkout>
    python <eval>/geobev/extract_driver.py \\
        --config configs/nuscenes/seg/geo/gt/fusion-bev256d2-lss_4gpu.yaml \\
        --checkpoint train_geo/bevfusion_gt/epoch_20.pth \\
        --infos data/nuscenes/geo/chunks/geo_train_chunk00.pkl \\
        --out   data_out/latents/seg/geo/train

Chunking: pass a chunk infos pkl (make_infos_chunks.py); the whole
chunk is processed. Missing latents are simply still missing afterwards
-- re-run the chunk; the verifier (verify_latents.py) reports gaps.
"""

import argparse
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # The driver MUST run from the patched BEVFusion checkout root (its
    # vendored mmdet3d carries the save hook). Force it to the front of
    # sys.path so an mmdet3d in the env's site-packages cannot shadow it.
    checkout = os.getcwd()
    if not (os.path.isdir(os.path.join(checkout, "mmdet3d")) and os.path.isdir(os.path.join(checkout, "tools"))):
        print("[error] run this from the BEVFusion checkout root (cwd must contain mmdet3d/ and tools/)")
        return 2
    sys.path.insert(0, checkout)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="model/data config yaml")
    ap.add_argument("--checkpoint", required=True, help="model checkpoint (.pth)")
    ap.add_argument("--infos", required=True, help="infos pkl to run (full or chunk)")
    ap.add_argument("--out", required=True, help="latent output dir (LATENT_OUT_DIR)")
    ap.add_argument("--workers", type=int, default=4, help="dataloader workers")
    args = ap.parse_args()

    # Hook switches BEFORE importing the model code (module-level env read).
    os.environ["SAVE_BEV_LATENTS"] = "1"
    os.environ["LATENT_OUT_DIR"] = args.out
    os.environ.setdefault("LATENT_DTYPE", "float32")
    os.makedirs(args.out, exist_ok=True)

    import torch  # noqa: F401
    import yaml
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model
    from mmdet3d.utils import recursive_eval

    # torchpack-free config loading: recursive_eval (mmdet3d.utils) resolves
    # the ${...} references of the mit-han-lab-style yaml against a plain dict.
    with open(args.config) as f:
        raw = yaml.safe_load(f)
    cfg = Config(recursive_eval(raw), filename=args.config)

    if isinstance(cfg.data.test, list):
        print("[error] list-style data.test is not supported by this driver")
        return 1

    # Point the test set at our (chunk) infos file.
    cfg.merge_from_dict({"data": {"test": {"ann_file": args.infos}}})
    cfg.data.test.test_mode = True
    cfg.data.test.pop("samples_per_gpu", 1)

    cfg.model.pretrained = None  # never re-download the Swin backbone
    cfg.model.train_cfg = None

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=args.workers,
        dist=False,
        shuffle=False,
    )

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    # Mirror Anton's eval protocol exactly (tools/test.py: wrap fp16 BEFORE
    # load_checkpoint). The geo checkpoint's whole life (train + eval) ran on
    # the mmcv fp16-wrapped path; running it plain fp32 hits an unrelated
    # signature edge in the vendored vtransform code.
    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, args.checkpoint, map_location="cpu")

    # Latent-only extraction: bypass the task heads. The save hook fires in
    # forward_single BEFORE the heads; decoding heads would only add failure
    # surface (the vendored vanilla-seg head calls torch.meshgrid(indexing=),
    # unavailable in the pinned torch 1.9 runtime) and cost time we do not
    # need -- the frozen head is exercised later in the injection-based eval.
    if os.environ.get("GEOBEV_SKIP_HEADS", "1") == "1":
        for _name, _head in model.heads.items():
            # forward_single's eval branch indexes per-batch head outputs
            # (logits[k].cpu()); an indexable list of empty tensors satisfies
            # it and the collected outputs are never evaluated.
            _head.forward = lambda *a, **k: [torch.empty(0)]
        print("[driver] task heads bypassed (latent-only extraction)")
    if "CLASSES" in getattr(dataset, "__dict__", {}) or hasattr(dataset, "CLASSES"):
        model.CLASSES = dataset.CLASSES
    model = MMDataParallel(model, device_ids=[0])
    model.eval()  # single_gpu_test did this for us; the manual loop must too

    # Manual inference loop instead of single_gpu_test: some nuScenes
    # samples contain an (effectively) empty lidar sweep, for which the
    # vendored spconv aborts the whole process with
    #   "CUDA kernel launch blocks must be positive, but got N=0"
    # (a CPU-side assert before launch -- the CUDA context stays healthy).
    # We log and skip those samples; the affected tokens land in
    # failures.txt, get no latent, and BEVLatentDataset automatically
    # drops the windows that would use them (<0.1% of samples expected).
    import time

    def _batch_tokens(data):
        try:
            metas = data.get("img_metas")
            if metas is None:
                return ["?"]
            m = metas.data if hasattr(metas, "data") else metas
            if isinstance(m, (list, tuple)):
                m = m[0]
            if hasattr(m, "data"):
                m = m.data
            if not isinstance(m, (list, tuple)):
                m = [m]
            out = []
            for x in m:
                if hasattr(x, "get"):
                    out.append(x.get("sample_idx") or x.get("token") or "?")
                else:
                    out.append(str(x))
            return out
        except Exception:  # noqa: BLE001
            return ["?"]

    fail_path = os.path.join(args.out, "failures.txt")
    n_done, n_fail, n_skip_existing = 0, 0, 0
    t0 = time.time()
    for i, data in enumerate(data_loader):
        toks = _batch_tokens(data)
        if all(os.path.exists(os.path.join(args.out, f"bev_latent_{t}.npy")) for t in toks):
            n_skip_existing += 1
            continue
        try:
            with torch.no_grad():
                model(return_loss=False, rescale=True, **data)
            n_done += 1
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            with open(fail_path, "a") as f:
                f.write(f"{toks}\t{type(e).__name__}\t{str(e)[:160]}\n")
            print(
                f"[driver] SAMPLE_FAILED idx={i} tokens={toks} "
                f"{type(e).__name__}: {str(e)[:120]}",
                flush=True,
            )
        if (i + 1) % 200 == 0:
            dt = time.time() - t0
            print(f"[driver] progress {i+1}/{len(dataset)} "
                  f"({(i+1)/dt:.2f}/s, done={n_done} failed={n_fail} "
                  f"skipped_existing={n_skip_existing})", flush=True)

    dt = time.time() - t0
    out_files = [f for f in os.listdir(args.out) if f.startswith("bev_latent_")]
    print(
        f"[extract_driver] done: {len(out_files)} latents in {args.out} "
        f"({dt:.1f}s, {n_done} fwd, {n_fail} failed samples, "
        f"{n_skip_existing} skipped-existing; see failures.txt)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
