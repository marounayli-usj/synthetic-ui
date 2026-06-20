"""Decode-threshold sweep on the TUNE split (design_recipe.md §6).

TUNE = dataset10k TRAIN stems 8500-8999 (never the benchmark val; the val is
read exactly once for the headline). One forward pass per screen caches the
sigmoided maps to disk; the sweep itself is pure-numpy decode + the shared
evaluator's matching (0 training FLOPs by the ledger convention).

Coordinate descent (2 rounds) over heat/side/mask thresholds, topk and the
proposal score caps; objective J = (AP50+AP75+AP90)/3 class-agnostic at
--max-det 400, tie-break center-click-free (AP only - no verifier in the
loop here; min_sides stays 3 pre-verifier, re-sweep {2,3} WITH the verifier
later per the recipe). dedupe_iou is not swept (invariant 2).

  python scripts/tune_decode.py --ckpt runs/dense.pt --data out/dataset10k \
      --stems 8500:9000 --out runs/decode_thresholds.json

The output JSON is consumed by guidet.train --thresholds (stage-2 live
mining), guidet.infer --thresholds and guidet.eval --thresholds.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guidet.eval import evaluate, load_gt  # noqa: E402
from guidet.grouping import TUNABLE_KEYS, detect_from_maps  # noqa: E402

GRID = {
    "heat_thresh": [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
    "side_thresh": [0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
    "mask_thresh": [0.40, 0.45, 0.50, 0.55, 0.60],
    "topk_corners": [300, 500],
    "sided_cap": [0.35, 0.50],
    "band_cap": [0.15, 0.25],
}
DEFAULTS = dict(heat_thresh=0.3, side_thresh=0.5, mask_thresh=0.5,
                topk_corners=300, sided_cap=0.5, band_cap=0.25)


def cache_maps(args, stems, gts, cache: Path):
    import torch
    from PIL import Image

    from guidet.infer import load_models, pad_to_16
    dev = torch.device(args.device)
    model, _ = load_models(args.ckpt, None, dev)
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, stem in enumerate(stems):
        f = cache / f"{stem}.npz"
        if f.exists():
            continue
        img = pad_to_16(Image.open(
            Path(args.data) / "images" / args.split / f"{stem}.png").convert("RGB"))
        x = torch.from_numpy(np.asarray(img, np.float32).transpose(2, 0, 1)
                             / 255.0)[None].to(dev)
        maps, _ = model.predict_maps(x)
        np.savez_compressed(f, **{k: v.astype(np.float16) for k, v in maps.items()})
        if (i + 1) % 50 == 0:
            print(f"  cached {i + 1}/{len(stems)} ({time.time() - t0:.0f}s)")
    print(f"maps cached: {len(stems)} screens -> {cache}")


def score_config(cfg, stems, gts, cache: Path, max_det: int):
    preds = {}
    for stem in stems:
        z = np.load(cache / f"{stem}.npz")
        maps = {k: z[k].astype(np.float32) for k in z.files}
        dets = detect_from_maps(maps, stride=4, **cfg)
        preds[stem] = [dict(cls=-1, score=float(d.score), box=tuple(d.box))
                       for d in dets]
    sub = {s: gts[s] for s in stems}
    r = evaluate(sub, preds, max_det=max_det)
    j = (r["AP50_agnostic"] + r["AP75_agnostic"] + r["AP90_agnostic"]) / 3
    return j, r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default="out/dataset10k")
    p.add_argument("--split", default="train")
    p.add_argument("--stems", default="8500:9000",
                   help="a:b numeric stem range of the tune split")
    p.add_argument("--limit", type=int, default=0,
                   help="subsample the tune split (smoke runs)")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--max-det", type=int, default=400)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cache", default="runs/tune_maps")
    p.add_argument("--out", default="runs/decode_thresholds.json")
    args = p.parse_args()

    a, b = (int(v) for v in args.stems.split(":"))
    gts = load_gt(Path(args.data), args.split)
    stems = [s for s in sorted(gts) if a <= int(s) < b]
    if not stems:
        raise SystemExit(f"no stems in [{a},{b}) under {args.data}/{args.split}")
    if args.limit:
        stems = stems[:args.limit]
    print(f"tune split: {len(stems)} screens (stems {stems[0]}..{stems[-1]})")
    cache = Path(args.cache)
    cache_maps(args, stems, gts, cache)

    best = dict(DEFAULTS)
    best_j, best_r = score_config(best, stems, gts, cache, args.max_det)
    print(f"defaults: J={best_j:.4f}")
    t0 = time.time()
    for rnd in range(args.rounds):
        for key, values in GRID.items():
            for v in values:
                if v == best[key]:
                    continue
                cfg = dict(best)
                cfg[key] = v
                j, r = score_config(cfg, stems, gts, cache, args.max_det)
                tag = ""
                if j > best_j:
                    best, best_j, best_r = cfg, j, r
                    tag = "  <- new best"
                print(f"[r{rnd + 1}] {key}={v}: J={j:.4f}{tag} "
                      f"({time.time() - t0:.0f}s)")
    out = {k: best[k] for k in TUNABLE_KEYS if k in best}
    out["J"] = round(best_j, 4)
    out["metrics"] = {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in best_r.items()
                      if isinstance(v, (int, float))}
    out["tune_split"] = dict(data=args.data, split=args.split,
                             stems=f"{stems[0]}:{stems[-1]}", n=len(stems))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"best J={best_j:.4f} {out}\nwrote {args.out}")


if __name__ == "__main__":
    main()
