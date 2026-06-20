"""Evaluation-sample bootstrap CIs for the WebUI transfer experiment (Table 7).

This adds 95% percentile confidence intervals to the class-agnostic transfer
metrics (AP@{0.5,0.75,0.9} + center-click accuracy) on the WebUI val split.
The intervals capture EVALUATION-SAMPLE variance ONLY -- the spread you would
see if you re-drew the 811-page evaluation set -- they do NOT capture
training-run (initialization/data-order) variance. For training variance one
must re-train each fine-tune condition under several seeds (see the TODO in the
manuscript / PROGRESS notes).

Method (no per-resample re-inference):
  1. Run inference ONCE per condition (ours = TinyGUIDetector ckpt; YOLO =
     cached prediction txts) to get per-image predictions, reusing
     guidet.eval's own loaders so the predictions are bit-identical to the
     point estimates in out/eval_webui_*.json.
  2. For each image and each IoU threshold, precompute the greedy 1-1 match
     (guidet.eval._greedy_match) -> per-prediction (score, tp) records and the
     per-image GT count. AP is a pure function of the pooled (score, tp)
     records + total GT, so a bootstrap resample of IMAGES just concatenates
     the precomputed records of the sampled image multiset and calls
     guidet.eval._ap. NO model runs inside the bootstrap loop.
  3. Center-click accuracy is read at a FIXED operating threshold (the best-F1
     agnostic IoU-0.5 threshold chosen on the FULL split, matching the point
     estimate in eval.evaluate) so the resampling varies only the evaluation
     sample, not the operating point.
  4. B=1000 resamples of the 811 images with replacement (seeded); report mean
     and 2.5 / 97.5 percentiles.

Outputs:
  out/bootstrap_transfer.json  {condition: {metric: {mean, lo95, hi95, point}}}
  out/bootstrap_table.tex       a ready-to-include LaTeX table

Run (all six conditions; ours arms run one CUDA inference pass each):
  RLPY scripts/bootstrap_transfer.py --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from guidet.eval import (
    _ap, _greedy_match, load_gt, preds_from_ckpt, preds_from_dir,
)
from guidet.synth import CLASSES

IOU_THRESHES = (0.5, 0.75, 0.9)

# ------------------------------------------------------------------ conditions
# Each entry: how to obtain per-image predictions on out/webui val.
#   kind="ckpt"  -> run TinyGUIDetector (ckpt [+ verifier], obj_thresh 0.05)
#   kind="pred"  -> load cached YOLO prediction txts from a labels dir
DATA = "out/webui"
SPLIT = "val"

CONDITIONS = {
    "ours_synthonly": dict(
        kind="ckpt", ckpt="runs/headline3_dense.pt",
        verifier="runs/headline4_verifier.pt"),
    "ours_real": dict(
        kind="ckpt", ckpt="runs/webui_ours_real_fair.pt",
        verifier="runs/webui_ours_real_fair_ver.pt"),
    "ours_ft": dict(
        kind="ckpt", ckpt="runs/webui_ours_ft_fair.pt",
        verifier="runs/webui_ours_ft_fair_ver.pt"),
    "yolo_synthonly": dict(
        kind="pred",
        pred_dir="runs/detect/runs/webui_yolo/synthonly_pred/labels"),
    "yolo_real": dict(
        kind="pred",
        pred_dir="runs/detect/runs/webui_yolo/real_pred/labels"),
    "yolo_synthft": dict(
        kind="pred",
        pred_dir="runs/detect/runs/webui_yolo/synthft_pred/labels"),
}

# Pretty names + display order for the LaTeX table.
PRETTY = {
    "ours_synthonly": "Ours, synthetic-only",
    "ours_real": "Ours, real-only",
    "ours_ft": r"Ours, synth$\rightarrow$ft",
    "yolo_synthonly": "YOLO26n, synthetic-only",
    "yolo_real": "YOLO26n, real-only",
    "yolo_synthft": r"YOLO26n, synth$\rightarrow$ft",
}
ORDER = ["ours_synthonly", "ours_real", "ours_ft",
         "yolo_synthonly", "yolo_real", "yolo_synthft"]


# --------------------------------------------------------------- per-image precompute
def gt_boxes_by_img(gts: dict) -> dict:
    """stem -> list of GT boxes (class-agnostic, exclusive pixels)."""
    out = {}
    for stem, doc in gts.items():
        out[stem] = [tuple(e["box"]) for e in doc["el"]]
    return out


def precompute_records(preds: dict, gtb: dict, max_det: int):
    """For each image: cap preds by score, then for every IoU threshold store
    the matched (score, tp) array; also store the GT count.

    Returns:
      per_img[stem] = {
        "n_gt": int,
        "rec": {iou_t: np.ndarray shape (n_pred, 2) of (score, tp)},
        "scores": np.ndarray (n_pred,)   # score-sorted, == eval order
      }
    """
    per = {}
    for stem, gboxes in gtb.items():
        p = sorted(preds.get(stem, []), key=lambda q: -q["score"])[:max_det]
        scores = np.array([q["score"] for q in p], float)
        rec = {}
        for t in IOU_THRESHES:
            tp, _ = _greedy_match(p, gboxes, t)
            rec[t] = np.array([scores, np.array(tp, float)], float).T \
                if len(p) else np.zeros((0, 2), float)
        per[stem] = dict(n_gt=len(gboxes), rec=rec, preds=p, gboxes=gboxes)
    return per


def full_operating_threshold(per: dict) -> float:
    """Best-F1 agnostic IoU-0.5 operating threshold over the FULL split --
    identical to guidet.eval.evaluate's choice (pooled (score, tp) @ IoU.5)."""
    scores, tps, n_gt = [], [], 0
    for stem, d in per.items():
        r = d["rec"][0.5]
        scores += list(r[:, 0])
        tps += list(r[:, 1])
        n_gt += d["n_gt"]
    s = np.array(scores, float)
    tp = np.array(tps, float)
    if len(s) == 0:
        return 0.0
    o = np.argsort(-s)
    tpc = np.cumsum(tp[o])
    rec = tpc / max(1, n_gt)
    prec = tpc / np.maximum(np.arange(1, len(s) + 1), 1e-9)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    k = int(np.argmax(f1))
    return float(s[o][k])


def click_counts_by_img(per: dict, thr: float) -> dict:
    """Per image, at fixed operating threshold thr: (n_click, n_gt).
    Re-derives the matched prediction for each GT (IoU-0.5 greedy on the
    thresholded preds), exactly as eval.evaluate does, then counts GT whose
    matched prediction's center falls inside the GT box."""
    out = {}
    for stem, d in per.items():
        p = [q for q in d["preds"] if q["score"] >= thr]
        gboxes = d["gboxes"]
        tpf, match = _greedy_match(p, gboxes, 0.5)
        gt_to_pred = {match[i]: i for i in range(len(p)) if match[i] >= 0}
        click = 0
        for j, g in enumerate(gboxes):
            if j in gt_to_pred:
                b = p[gt_to_pred[j]]["box"]
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                x0, y0, x1, y1 = g
                click += int(x0 <= cx < x1 and y0 <= cy < y1)
        out[stem] = (click, len(gboxes))
    return out


# ----------------------------------------------------------------- metrics on a subset
def ap_on_subset(per: dict, stems: list[str], iou_t: float) -> float:
    """Pool (score, tp) over the (multiset of) sampled stems -> agnostic AP."""
    recs, n_gt = [], 0
    for stem in stems:
        d = per[stem]
        recs.append(d["rec"][iou_t])
        n_gt += d["n_gt"]
    if n_gt == 0:
        return float("nan")
    if not recs:
        return 0.0
    R = np.concatenate(recs, axis=0)
    if R.shape[0] == 0:
        return 0.0
    return _ap(R[:, 0], R[:, 1], n_gt)


def click_on_subset(clicks: dict, stems: list[str]) -> float:
    c = g = 0
    for stem in stems:
        ci, gi = clicks[stem]
        c += ci
        g += gi
    return c / max(1, g)


# ------------------------------------------------------------------------ bootstrap
def bootstrap_condition(per: dict, clicks: dict, stems: list[str],
                        B: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(stems)
    stems_arr = np.array(stems)
    metrics = {f"AP{int(t*100)}_agnostic": [] for t in IOU_THRESHES}
    metrics["center_click_acc"] = []
    # point estimate on the full set (== eval.evaluate)
    point = {f"AP{int(t*100)}_agnostic": ap_on_subset(per, stems, t)
             for t in IOU_THRESHES}
    point["center_click_acc"] = click_on_subset(clicks, stems)
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        samp = list(stems_arr[idx])
        for t in IOU_THRESHES:
            metrics[f"AP{int(t*100)}_agnostic"].append(
                ap_on_subset(per, samp, t))
        metrics["center_click_acc"].append(click_on_subset(clicks, samp))
    out = {}
    for m, vals in metrics.items():
        v = np.array(vals, float)
        out[m] = dict(
            point=round(float(point[m]), 5),
            mean=round(float(np.mean(v)), 5),
            lo95=round(float(np.percentile(v, 2.5)), 5),
            hi95=round(float(np.percentile(v, 97.5)), 5),
        )
    return out


def get_preds(cfg: dict, gts: dict, device: str) -> dict:
    if cfg["kind"] == "pred":
        return preds_from_dir(Path(cfg["pred_dir"]), gts)
    group_kw = {"obj_thresh": 0.05}
    return preds_from_ckpt(Path(DATA), SPLIT, gts, cfg["ckpt"],
                           cfg.get("verifier"), device, group_kw)


# --------------------------------------------------------------------------- LaTeX
def write_latex(results: dict, path: Path, B: int):
    METRICS = [("AP50_agnostic", "AP@0.5"), ("AP75_agnostic", "AP@0.75"),
               ("AP90_agnostic", "AP@0.9"), ("center_click_acc", "center-click")]
    L = []
    L.append(r"% Auto-generated by scripts/bootstrap_transfer.py -- do not edit by hand.")
    L.append(r"\begin{table}[t]")
    L.append(r"\centering")
    L.append(r"\caption{Class-agnostic WebUI-val transfer metrics with "
             r"95\% bootstrap confidence intervals. Each cell is "
             r"mean~[lo, hi] over $B=" + str(B) + r"$ resamples of the "
             r"811 evaluation IMAGES with replacement (seeded). The intervals "
             r"capture \emph{evaluation-sample} variance only, not "
             r"training-run variance. Center-click is read at the full-split "
             r"best-F1 operating point.}")
    L.append(r"\label{tab:bootstrap_transfer}")
    L.append(r"\begin{tabular}{l" + "c" * len(METRICS) + r"}")
    L.append(r"\toprule")
    L.append("Condition & " + " & ".join(d for _, d in METRICS) + r" \\")
    L.append(r"\midrule")
    for cond in ORDER:
        if cond not in results:
            continue
        r = results[cond]
        cells = []
        for key, _ in METRICS:
            if key in r:
                m = r[key]
                cells.append(f"{m['mean']:.3f}~[{m['lo95']:.3f}, {m['hi95']:.3f}]")
            else:
                cells.append("--")
        L.append(PRETTY.get(cond, cond) + " & " + " & ".join(cells) + r" \\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table}")
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu",
                    help="device for ours-ckpt inference passes")
    ap.add_argument("--B", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=20260615)
    ap.add_argument("--max-det", type=int, default=400)
    ap.add_argument("--conditions", default=",".join(ORDER),
                    help="comma-separated subset of conditions to run")
    ap.add_argument("--out-json", default="out/bootstrap_transfer.json")
    ap.add_argument("--out-tex", default="out/bootstrap_table.tex")
    a = ap.parse_args()

    gts = load_gt(Path(DATA), SPLIT)
    stems = sorted(gts.keys())
    gtb = gt_boxes_by_img(gts)
    print(f"WebUI {SPLIT}: {len(stems)} images, "
          f"{sum(len(v) for v in gtb.values())} GT boxes")

    want = [c.strip() for c in a.conditions.split(",") if c.strip()]
    results = {}
    for ci, cond in enumerate(want):
        cfg = CONDITIONS[cond]
        print(f"\n[{cond}] inference ({cfg['kind']}) ...")
        preds = get_preds(cfg, gts, a.device)
        npred = sum(len(v) for v in preds.values())
        print(f"  {npred} raw predictions")
        per = precompute_records(preds, gtb, a.max_det)
        thr = full_operating_threshold(per)
        clicks = click_counts_by_img(per, thr)
        print(f"  operating thr (best-F1, full split, agnostic IoU.5) = {thr:.4f}")
        # per-condition seed so conditions are independent but reproducible
        res = bootstrap_condition(per, clicks, stems, a.B, a.seed + ci)
        results[cond] = res
        for m in ("AP50_agnostic", "AP75_agnostic", "AP90_agnostic",
                  "center_click_acc"):
            d = res[m]
            print(f"    {m:18s} {d['mean']:.4f} "
                  f"[{d['lo95']:.4f}, {d['hi95']:.4f}]  (point {d['point']:.4f})")

    meta = dict(B=a.B, seed=a.seed, resampling_unit="image",
                n_images=len(stems), max_det=a.max_det,
                variance="evaluation-sample only (NOT training-run variance)",
                note="center-click read at full-split best-F1 IoU-0.5 "
                     "agnostic operating point")
    payload = dict(_meta=meta, conditions=results)
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(payload, indent=1))
    print(f"\nwrote {a.out_json}")
    write_latex(results, Path(a.out_tex), a.B)
    print(f"wrote {a.out_tex}")


if __name__ == "__main__":
    main()
