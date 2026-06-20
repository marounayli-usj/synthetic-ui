"""Shared evaluator for the YOLO26n comparison: ONE implementation scores
every model, so protocol differences can never favor a side.

Ground truth comes from a dataset directory written by
``scripts/gen_dataset.py`` (the ``gt/*.json`` sidecars carry parent links and
border flags that YOLO label txts cannot). Predictions come from either:

* ``--pred-dir DIR``  - one ``<stem>.txt`` per image, YOLO style:
  ``cls cx cy w h [conf]`` normalized (Ultralytics ``save_txt=True,
  save_conf=True`` output, or our ``infer --save-txt``). A missing conf
  defaults to 1.0, so a labels/ directory doubles as an oracle.
* ``--ckpt PATH [--verifier PATH]`` - run TinyGUIDetector on the split.

Metrics:

* AP@{0.5, 0.75, 0.9} - class-aware mAP (mean over classes with GT) and
  class-agnostic AP (pure geometry; use this for an unclassified detector
  stage, whose class -1 predictions can never match class-aware).
* Center-click accuracy - at the best-F1 operating point (chosen per model
  on this split, IoU 0.5 agnostic): fraction of ALL GT elements whose
  matched prediction's center falls inside the GT box.
* Parent-tree F1 - containment edges. Parents are derived from predicted
  boxes for EVERY model with the same rule (``grouping.assign_parents``,
  smallest container with IoA >= 0.9), the same way our decode derives them.
* Recall@0.5 by GT group (bordered / partial-sided / borderless) and
  AP@0.5 by class and by DPI scale.

Detections are capped at ``--max-det`` (default 400) per image: GUI screens
carry up to ~200 true boxes, so COCO's default of 100 would clip recall.

  python -m guidet.eval --data out/dataset500 --split val --pred-dir preds/
  python -m guidet.eval --data out/dataset500 --split val --ckpt runs/dense.pt
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .grouping import Detection, assign_parents, iou
from .synth import CLASSES

IOU_THRESHES = (0.5, 0.75, 0.9)


# ------------------------------------------------------------------ inputs --
def load_gt(root: Path, split: str) -> dict:
    """stem -> sidecar doc (el, content, width, height, scale, seed)."""
    docs = {}
    for p in sorted((root / "gt" / split).glob("*.json")):
        docs[p.stem] = json.loads(p.read_text())
    if not docs:
        raise FileNotFoundError(f"no GT sidecars under {root}/gt/{split}")
    return docs


def load_pred_txt(path: Path, W: int, H: int) -> list[dict]:
    """YOLO txt -> [{cls, score, box}] in full-res pixels (exclusive)."""
    out = []
    if not path.exists():
        return out
    for ln in path.read_text().splitlines():
        f = ln.split()
        if len(f) < 5:
            continue
        ci = int(float(f[0]))
        cx, cy, w, h = (float(v) for v in f[1:5])
        score = float(f[5]) if len(f) > 5 else 1.0
        out.append(dict(cls=ci, score=score,
                        box=((cx - w / 2) * W, (cy - h / 2) * H,
                             (cx + w / 2) * W, (cy + h / 2) * H)))
    return out


def preds_from_dir(pred_dir: Path, gts: dict) -> dict:
    return {stem: load_pred_txt(pred_dir / f"{stem}.txt",
                                doc["width"], doc["height"])
            for stem, doc in gts.items()}


def preds_from_ckpt(root: Path, split: str, gts: dict, ckpt: str,
                    verifier: str | None, device: str,
                    group_kw: dict | None = None) -> dict:
    import torch  # lazy: txt mode stays torch-free
    from PIL import Image

    from .infer import detect, load_models
    from .synth import CLS_INDEX
    dev = torch.device(device)
    model, ver = load_models(ckpt, verifier, dev)
    out = {}
    for stem in gts:
        img = Image.open(root / "images" / split / f"{stem}.png")
        dets = detect(img, model, ver, dev, **(group_kw or {}))
        out[stem] = [dict(cls=CLS_INDEX.get(d.cls, -1), score=float(d.score),
                          box=tuple(d.box)) for d in dets]
    return out


# ---------------------------------------------------------------- matching --
def _greedy_match(preds: list[dict], gt_boxes: list, iou_t: float):
    """Greedy 1-1 match, predictions in descending score order.
    Returns tp flags aligned with the sorted predictions + matched gt idx."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i]["score"])
    taken = [False] * len(gt_boxes)
    tp = [0] * len(preds)
    match = [-1] * len(preds)
    for i in order:
        best, bj = 0.0, -1
        for j, g in enumerate(gt_boxes):
            if taken[j]:
                continue
            v = iou(preds[i]["box"], g)
            if v > best:
                best, bj = v, j
        if bj >= 0 and best >= iou_t:
            taken[bj] = True
            tp[i] = 1
            match[i] = bj
    return tp, match


def _ap(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> float:
    """All-point AP (area under the precision envelope), VOC2010/COCO style."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    o = np.argsort(-scores)
    tp = np.cumsum(tps[o])
    fp = np.cumsum(1 - tps[o])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    # precision envelope
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    idx = np.where(np.diff(np.concatenate(([0.0], rec))) > 0)[0]
    return float(np.sum(prec[idx] * np.diff(np.concatenate(([0.0], rec)))[idx]))


def _collect(preds_by_img, gts_by_img, iou_t, cls=None):
    """Pool (score, tp) over the dataset for one class (None = agnostic)."""
    scores, tps, n_gt = [], [], 0
    for stem, gts in gts_by_img.items():
        g = [e for e in gts if cls is None or e["cls_i"] == cls]
        p = [q for q in preds_by_img.get(stem, [])
             if cls is None or q["cls"] == cls]
        n_gt += len(g)
        tp, _ = _greedy_match(p, [e["box"] for e in g], iou_t)
        scores += [q["score"] for q in p]
        tps += tp
    return np.array(scores, float), np.array(tps, float), n_gt


# ----------------------------------------------------------------- metrics --
def evaluate(gts: dict, preds: dict, max_det: int = 400) -> dict:
    # cap detections per image by score (GUI screens are dense)
    preds = {s: sorted(p, key=lambda q: -q["score"])[:max_det]
             for s, p in preds.items()}
    gt_items = {}
    for stem, doc in gts.items():
        els = []
        for e in doc["el"]:
            els.append(dict(cls_i=CLASSES.index(e["cls"]), box=tuple(e["box"]),
                            parent=e["parent"], border=e["border"],
                            sides=e["sides"], id=e["id"]))
        gt_items[stem] = els

    res = dict(images=len(gts),
               gt_boxes=sum(len(v) for v in gt_items.values()),
               pred_boxes=sum(len(v) for v in preds.values()))

    # --- AP, agnostic + class-aware ---
    for t in IOU_THRESHES:
        s, tp, n = _collect(preds, gt_items, t)
        res[f"AP{int(t * 100)}_agnostic"] = _ap(s, tp, n)
        per_cls = {}
        for ci, cname in enumerate(CLASSES):
            s, tp, n = _collect(preds, gt_items, t, cls=ci)
            if n > 0:
                per_cls[cname] = _ap(s, tp, n)
        res[f"mAP{int(t * 100)}"] = float(np.mean(list(per_cls.values())))
        if t == 0.5:
            res["AP50_per_class"] = {k: round(v, 4) for k, v in per_cls.items()}

    # --- best-F1 operating point (agnostic, IoU .5) ---
    s, tp, n_gt = _collect(preds, gt_items, 0.5)
    o = np.argsort(-s)
    tpc = np.cumsum(tp[o])
    rec = tpc / max(1, n_gt)
    prec = tpc / np.maximum(np.arange(1, len(s) + 1), 1e-9)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    if len(f1):
        k = int(np.argmax(f1))
        thr = float(s[o][k])
        res.update(op_thresh=thr, op_precision=float(prec[k]),
                   op_recall=float(rec[k]), op_f1=float(f1[k]))
    else:
        thr = 0.0
        res.update(op_thresh=0.0, op_precision=0.0, op_recall=0.0, op_f1=0.0)

    # --- center-click + parent-F1 + group recall at the operating point ---
    click = 0
    grp_hit = defaultdict(int)
    grp_tot = defaultdict(int)
    e_tp = e_pred = e_gt = 0
    scale_pool = defaultdict(lambda: [[], [], 0])  # scale -> scores, tps, n
    for stem, els in gt_items.items():
        p = [q for q in preds.get(stem, []) if q["score"] >= thr]
        tpf, match = _greedy_match(p, [e["box"] for e in els], 0.5)
        gt_to_pred = {match[i]: i for i in range(len(p)) if match[i] >= 0}
        for j, e in enumerate(els):
            grp = ("bordered" if e["border"]
                   else "partial-sided" if e["sides"] else "borderless")
            grp_tot[grp] += 1
            if j in gt_to_pred:
                grp_hit[grp] += 1
                b = p[gt_to_pred[j]]["box"]
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                x0, y0, x1, y1 = e["box"]
                click += int(x0 <= cx < x1 and y0 <= cy < y1)
        # parent edges: derived for every model from its boxes (same rule)
        dets = [Detection(box=q["box"], score=q["score"], source="eval")
                for q in p]
        assign_parents(dets)
        id_by_idx = {j: e["id"] for j, e in enumerate(els)}
        gt_parent = {e["id"]: e["parent"] for e in els}
        pred_to_gt = {i: match[i] for i in range(len(p)) if match[i] >= 0}
        for i, d in enumerate(dets):
            if d.parent < 0:
                continue
            e_pred += 1
            gi, gp = pred_to_gt.get(i), pred_to_gt.get(d.parent)
            if (gi is not None and gp is not None
                    and gt_parent[id_by_idx[gi]] == id_by_idx[gp]):
                e_tp += 1
        e_gt += sum(1 for e in els if e["parent"] is not None)
        # per-scale AP pool (agnostic, IoU .5, all preds)
        sc = gts[stem].get("scale", 1.0)
        tp_all, _ = _greedy_match(preds.get(stem, []),
                                  [e["box"] for e in els], 0.5)
        pool = scale_pool[sc]
        pool[0] += [q["score"] for q in preds.get(stem, [])]
        pool[1] += tp_all
        pool[2] += len(els)

    res["center_click_acc"] = click / max(1, res["gt_boxes"])
    ep = e_tp / max(1, e_pred)
    er = e_tp / max(1, e_gt)
    res["parent_f1"] = 2 * ep * er / max(1e-9, ep + er)
    res["parent_precision"], res["parent_recall"] = ep, er
    res["recall50_by_group"] = {g: grp_hit[g] / grp_tot[g]
                                for g in sorted(grp_tot)}
    res["AP50_by_scale"] = {
        str(sc): round(_ap(np.array(p[0]), np.array(p[1]), p[2]), 4)
        for sc, p in sorted(scale_pool.items())}
    return res


def report(res: dict) -> str:
    L = [f"images {res['images']}  GT {res['gt_boxes']}  "
         f"preds {res['pred_boxes']}",
         "              agnostic   class-aware(mAP)"]
    for t in IOU_THRESHES:
        L.append(f"AP@{t:<4}      {res[f'AP{int(t*100)}_agnostic']:.4f}     "
                 f"{res[f'mAP{int(t*100)}']:.4f}")
    L.append(f"operating point: thr={res['op_thresh']:.3f} "
             f"P={res['op_precision']:.3f} R={res['op_recall']:.3f} "
             f"F1={res['op_f1']:.3f}")
    L.append(f"center-click accuracy: {res['center_click_acc']:.4f}")
    L.append(f"parent-tree F1: {res['parent_f1']:.4f} "
             f"(P={res['parent_precision']:.3f} R={res['parent_recall']:.3f})")
    L.append("recall@0.5 by group: " + "  ".join(
        f"{g}={v:.3f}" for g, v in res["recall50_by_group"].items()))
    L.append("AP@0.5 by scale: " + "  ".join(
        f"{k}x={v:.3f}" for k, v in res["AP50_by_scale"].items()))
    L.append("AP@0.5 by class: " + "  ".join(
        f"{k}={v:.3f}" for k, v in sorted(res["AP50_per_class"].items())))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="dataset dir (gen_dataset.py)")
    ap.add_argument("--split", default="val")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred-dir", help="YOLO-format prediction txts")
    src.add_argument("--ckpt", help="run TinyGUIDetector checkpoint")
    ap.add_argument("--verifier", default=None)
    ap.add_argument("--thresholds", default=None,
                    help="tuned decode thresholds JSON (--ckpt mode only)")
    ap.add_argument("--obj-thresh", type=float, default=None,
                    help="verifier objectness gate (--ckpt mode). Default is "
                         "per-objective: 0.5 for binary ckpts, 0.05 for "
                         "objective='iou' ckpts - the SAME low gate the h4 "
                         "--calibration baseline used, so iou numbers are "
                         "read at a comparable operating point (the PR sweep "
                         "sets the threshold; see infer.resolve_obj_thresh)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-det", type=int, default=400)
    ap.add_argument("--calibration", default=None,
                    help="per-source score calibration JSON "
                         "(scripts/calibrate_scores.py)")
    ap.add_argument("--out", default=None, help="write metrics JSON here")
    a = ap.parse_args()

    root = Path(a.data)
    gts = load_gt(root, a.split)
    if a.pred_dir:
        preds = preds_from_dir(Path(a.pred_dir), gts)
    else:
        group_kw = {}
        if a.thresholds:
            from .grouping import load_decode_config
            group_kw = load_decode_config(a.thresholds)
        if a.obj_thresh is not None:
            group_kw["obj_thresh"] = a.obj_thresh
        if a.calibration:
            group_kw["score_mode"] = "calibrated"
            group_kw["calibration"] = json.loads(
                Path(a.calibration).read_text())
            group_kw.setdefault("obj_thresh", 0.05)
        preds = preds_from_ckpt(root, a.split, gts, a.ckpt, a.verifier,
                                a.device, group_kw or None)
    res = evaluate(gts, preds, a.max_det)
    print(report(res))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
