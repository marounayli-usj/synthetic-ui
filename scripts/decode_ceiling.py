"""GT-maps decode ceiling: best-IoU recall@{.5,.75,.9} per GT group/class.

Runs the real ``guidet.grouping.detect_from_maps`` on PERFECT maps from
``make_targets`` - the training-independent decode ceiling (gap_decomposition
convention, but through the integrated pipeline incl. dedupe). Used to verify
the Phase 1/2 decode extensions (out/analysis/design_decode.md) and as the
before/after artifact for the round-trip analysis.

  python scripts/decode_ceiling.py --data out/dataset10k --split val --limit 100
  python scripts/decode_ceiling.py --seeds 3000:3030          # gen_screen source
  python scripts/decode_ceiling.py ... --no-propose           # base decode
  python scripts/decode_ceiling.py ... --no-bex               # drop bex/mx maps
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guidet.grouping import detect_from_maps  # noqa: E402
from guidet.labels import make_targets  # noqa: E402

IOUS = (0.5, 0.75, 0.9)


def group_of(e) -> str:
    if e["border"]:
        return "bordered"
    return "partial-sided" if e.get("sides") else "borderless"


def best_iou(gt_boxes: np.ndarray, boxes) -> np.ndarray:
    if not len(boxes):
        return np.zeros(len(gt_boxes), np.float32)
    c = np.asarray(boxes, np.float32).reshape(-1, 4)
    ix0 = np.maximum(gt_boxes[:, None, 0], c[None, :, 0])
    iy0 = np.maximum(gt_boxes[:, None, 1], c[None, :, 1])
    ix1 = np.minimum(gt_boxes[:, None, 2], c[None, :, 2])
    iy1 = np.minimum(gt_boxes[:, None, 3], c[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    ag = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    ac = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    return (inter / np.maximum(ag[:, None] + ac[None, :] - inter, 1e-9)).max(1)


def iter_screens(args):
    if args.data:
        from guidet.data import _GTView
        root = Path(args.data)
        stems = sorted(p.stem for p in (root / "gt" / args.split).glob("*.json"))
        if args.limit:
            stems = stems[:args.limit]
        for stem in stems:
            doc = json.loads((root / "gt" / args.split / f"{stem}.json").read_text())
            W = int(np.ceil(doc["width"] / 16) * 16)
            H = int(np.ceil(doc["height"] / 16) * 16)
            yield stem, _GTView(doc), W, H
    else:
        from guidet.synth import gen_screen
        a, b = (int(v) for v in args.seeds.split(":"))
        for seed in range(a, b):
            _, gt, _ = gen_screen(args.width, args.height, seed=seed)
            yield str(seed), gt, args.width, args.height


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=None, help="dataset dir (gt sidecars)")
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seeds", default="3000:3030", help="a:b gen_screen range")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--no-propose", action="store_true")
    p.add_argument("--no-bex", action="store_true",
                   help="strip bex/mx channels before decoding")
    p.add_argument("--out", default=None, help="write JSON here")
    args = p.parse_args()

    import inspect
    kw = {}
    if "propose" in inspect.signature(detect_from_maps).parameters:
        kw["propose"] = not args.no_propose  # kwarg exists only after Phase 1

    rows = []
    t0 = time.time()
    n_scr = 0
    for stem, gt, W, H in iter_screens(args):
        t = make_targets(gt, W, H, stride=4)
        if args.no_bex:
            t = {k: v for k, v in t.items() if k not in ("bex", "mx", "bexmask")}
        dets = detect_from_maps(t, stride=4, **kw)
        gt_boxes = np.array([e["box"] for e in gt.el], np.float32)
        bi = best_iou(gt_boxes, [d.box for d in dets])
        for j, e in enumerate(gt.el):
            rows.append((group_of(e), e["cls"], float(bi[j])))
        n_scr += 1
    print(f"{n_scr} screens, {len(rows)} GT, {time.time() - t0:.1f}s")

    def table(pred):
        v = np.array([r[2] for r in rows if pred(r)])
        if not len(v):
            return None
        return {f"r{int(t * 100)}": round(float((v >= t).mean()), 4)
                for t in IOUS} | {"n": int(len(v))}

    res = {"overall": table(lambda r: True)}
    for g in ("bordered", "partial-sided", "borderless"):
        res[g] = table(lambda r, g=g: r[0] == g)
    for c in sorted({r[1] for r in rows}):
        res[f"cls:{c}"] = table(lambda r, c=c: r[1] == c)
    for k, v in res.items():
        if v:
            print(f"{k:>18}: {v['r50']:.4f} / {v['r75']:.4f} / {v['r90']:.4f}"
                  f"  (n={v['n']})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
