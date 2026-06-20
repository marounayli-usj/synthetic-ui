"""Fit per-source score calibration P(TP | decode_score, obj) on the TUNE
split and write runs/calibration.json, consumed by detect(score_mode=
"calibrated", calibration=...). Solves the cross-source scale mismatch:
proposal decode scores are capped (<=0.5/0.25) and not comparable to
rect/blob scores, so neither the raw product nor any fixed heuristic ranks
them jointly - a tiny logistic per source does.

  python scripts/calibrate_scores.py --ckpt runs/headline2_dense.pt \
      --verifier runs/headline2_verifier.pt --data out/dataset10k \
      --stems 8650:9000 --thresholds runs/headline2_thresholds.json \
      --out runs/calibration.json

Only meaningful for legacy objective="binary" verifiers: an objective="iou"
verifier predicts IoU directly (one regressor on one target scale) and
detect() ranks by it, ignoring any calibration (the script refuses to fit
one for such checkpoints). NOTE: target-scale comparability is not yet
demonstrated comparability in practice - verify with a per-source
predicted-vs-true-IoU reliability plot on the TUNE split before treating
the iou objective as superseding this calibration (guidet/verifier.py
module docstring).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from guidet.eval import load_gt
from guidet.grouping import iou, load_decode_config
from guidet.infer import detect, load_models


def fit_isotonic(s: np.ndarray, y: np.ndarray, n_knots: int = 32):
    """Isotonic regression of P(TP | s) via pool-adjacent-violators, exported
    as interpolation knots. Monotone in s => preserves within-source ranking
    exactly (per-source AP cannot degrade); the common probability scale
    makes cross-source interleaving meaningful."""
    order = np.argsort(s)
    s_sorted, y_sorted = s[order], y[order]
    # PAV: blocks of (mean, weight)
    means, weights, lefts = [], [], []
    for i in range(len(s_sorted)):
        means.append(float(y_sorted[i]))
        weights.append(1.0)
        lefts.append(float(s_sorted[i]))
        while len(means) > 1 and means[-2] >= means[-1]:
            m2, w2 = means.pop(), weights.pop()
            lefts.pop()
            means[-1] = (means[-1] * weights[-1] + m2 * w2) / (weights[-1] + w2)
            weights[-1] += w2
    xs = np.array(lefts)
    ps = np.array(means)
    # thin to interpolation knots
    if len(xs) > n_knots:
        idx = np.unique(np.linspace(0, len(xs) - 1, n_knots).astype(int))
        xs, ps = xs[idx], ps[idx]
    return dict(x=[round(float(v), 6) for v in xs],
                p=[round(float(v), 6) for v in ps])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--verifier", required=True)
    ap.add_argument("--data", default="out/dataset10k")
    ap.add_argument("--stems", default="8650:9000",
                    help="train-split stem range (TUNE side; never val)")
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--out", default="runs/calibration.json")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    root = Path(a.data)
    lo, hi = (int(v) for v in a.stems.split(":"))
    gts = {s: d for s, d in load_gt(root, "train").items()
           if lo <= int(s) < hi}
    group_kw = load_decode_config(a.thresholds) if a.thresholds else {}
    dev = torch.device(a.device)
    model, ver = load_models(a.ckpt, a.verifier, dev)
    if getattr(ver, "objective", "binary") == "iou":
        raise SystemExit(
            "verifier objective='iou': detect() ranks by predicted IoU "
            "(cross-source comparable by construction) and ignores isotonic "
            "calibration - nothing to fit for this checkpoint.")

    rows = {}  # source -> list[(decode_score, obj, is_tp)]
    for stem, doc in sorted(gts.items()):
        img = Image.open(root / "images" / "train" / f"{stem}.png")
        dets = detect(img, model, ver, dev, obj_thresh=0.05,
                      score_mode="mixed", **group_kw)
        boxes = [tuple(e["box"]) for e in doc["el"]]
        taken = [False] * len(boxes)
        for d in sorted(dets, key=lambda d: -d.score):
            best, bj = 0.0, -1
            for j, b in enumerate(boxes):
                if taken[j]:
                    continue
                v = iou(d.box, b)
                if v > best:
                    best, bj = v, j
            if best >= 0.5:
                taken[bj] = True
            # label = mean TP indicator over the benchmark's three IoU
            # thresholds: ranking by its calibrated expectation optimizes the
            # average of AP@{.5,.75,.9} instead of @.5 alone (which promoted
            # coarse band proposals above precisely-snapped boxes at @.9)
            y = (float(best >= 0.5) + float(best >= 0.75)
                 + float(best >= 0.9)) / 3.0
            rows.setdefault(d.source, []).append(
                (d.decode_score, d.obj_p, y))

    cal = {}
    everything = []
    for src, r in rows.items():
        arr = np.array(r)
        everything.append(arr)
        s = arr[:, 0] * arr[:, 1]  # the per-source statistic: decode * obj
        if len(arr) >= 200 and 0 < arr[:, 2].mean():
            cal[src] = fit_isotonic(s, arr[:, 2])
            cal[src]["n"] = len(arr)
            cal[src]["tp_rate"] = round(float(arr[:, 2].mean()), 4)
    allr = np.vstack(everything)
    cal["_global"] = fit_isotonic(allr[:, 0] * allr[:, 1], allr[:, 2])
    cal["_global"]["n"] = len(allr)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(cal, indent=1))
    print(f"wrote {a.out}: " + ", ".join(
        f"{k}(n={v['n']})" for k, v in cal.items()))


if __name__ == "__main__":
    main()
