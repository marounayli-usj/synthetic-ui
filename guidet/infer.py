"""Inference: screenshot -> detections (+ class via verifier) -> overlay/JSON.

  python -m guidet.infer --image shot.png --ckpt runs/dense.pt \
      --verifier runs/verifier.pt --out out/detections.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .grouping import assign_parents, dedupe, detect_from_maps
from .model import DEFAULT_ARCH, TinyGUIDetector
from .synth import CLASSES
from .verifier import (REFINE_IOU, VerifierV2, apply_refinement,
                       geo_features, load_verifier_state)

OBJ_THRESH_BINARY = 0.5  # legacy gate: sigmoid(obj) = P(TP@.5)
OBJ_THRESH_IOU = 0.05    # iou ckpts: sigmoid(obj) = predicted IoU. Keep the
#                          PR tail and let the score sweep set the operating
#                          point - the SAME low gate the h4 --calibration
#                          baseline was measured at (eval.py), so iou-ckpt
#                          numbers are comparable to the .8840 scoreboard row.


def resolve_obj_thresh(obj_thresh: float | None, iou_mode: bool) -> float:
    """None -> per-objective default. iou checkpoints MUST be read at the
    low 0.05 gate (h4's calibration operating point): a 0.5 gate on
    predicted IoU truncates the PR tail BEFORE the sweep and makes the
    refinement head's [REFINE_IOU, .5) design band unreachable end-to-end."""
    if obj_thresh is not None:
        return obj_thresh
    return OBJ_THRESH_IOU if iou_mode else OBJ_THRESH_BINARY


def pad_to_16(img: Image.Image) -> Image.Image:
    w, h = img.size
    pw, ph = (-w) % 16, (-h) % 16
    if pw == 0 and ph == 0:
        return img
    out = Image.new("RGB", (w + pw, h + ph), img.getpixel((w - 1, h - 1)))
    out.paste(img, (0, 0))
    return out


@torch.no_grad()
def detect(image: Image.Image, model: TinyGUIDetector,
           verifier: VerifierV2 | None = None, device="cpu",
           obj_thresh: float | None = None, score_mode: str = "mixed",
           calibration: dict | None = None, **group_kw):
    img = pad_to_16(image.convert("RGB"))
    x = torch.from_numpy(np.asarray(img, np.float32).transpose(2, 0, 1)
                         / 255.0)[None].to(device)
    maps, stack = model.predict_maps(x)
    dets = detect_from_maps(maps, stride=model.STRIDE, **group_kw)
    if verifier is not None and dets:
        iou_mode = getattr(verifier, "objective", "binary") == "iou"
        obj_thresh = resolve_obj_thresh(obj_thresh, iou_mode)
        boxes = [d.box for d in dets]
        geo = torch.tensor([geo_features(d.box, img.width, img.height, d.sides)
                            for d in dets], dtype=torch.float32, device=device)
        obj_l, cls_l, deltas = verifier(stack[0], boxes, geo,
                                        stride=model.STRIDE)
        obj = torch.sigmoid(obj_l).cpu().numpy()
        cls = torch.softmax(cls_l, -1).cpu().numpy()
        deltas = deltas.cpu().numpy()
        kept = []
        for d, o, c, dl in zip(dets, obj, cls, deltas):
            if o < obj_thresh:
                continue
            d.obj_p = float(o)
            d.decode_score = float(d.score)
            if iou_mode:
                # objective="iou": sigmoid(obj) IS the predicted IoU vs GT - 
                # one regressor on one TARGET scale for every candidate
                # source, so detect() ranks by it directly (score_mode/
                # calibration are ignored for such checkpoints; they remain
                # for legacy binary ones). Caveats - per-source training
                # coverage and the E[IoU]-vs-P(IoU>=.5) ranking tradeoff - 
                # in the verifier module docstring.
                # Refinement deltas land AFTER the full decode (incl.
                # bex_snap, inside detect_from_maps) and BEFORE
                # assign_parents, gated on the model's OWN quality estimate:
                # the masked L1 trains the head only at matched IoU >=
                # REFINE_IOU, so below predicted REFINE_IOU the deltas are
                # unsupervised extrapolation and must not be applied.
                d.score = float(o)
                if o >= REFINE_IOU:
                    d.box = apply_refinement(d.box, dl, img.width, img.height)
            # Decode scores are CAPPED for proposal sources (<=0.5,
            # load-bearing for dedupe ordering), so the raw product pins
            # proposals below high operating points; pure verifier confidence
            # ranks ~10 mAP50 worse; mixing the two scales uncalibrated is
            # worse still (measured on the tune split - see PROGRESS Round 6
            # iter 3). "calibrated" ranks by a per-source logistic fit of
            # P(TP | decode score, obj) learned on the TUNE split
            # (scripts/calibrate_scores.py); falls back to the product where
            # no calibration is supplied.
            elif score_mode == "calibrated" and calibration:
                cal = calibration.get(d.source) or calibration.get("_global")
                d.score = float(np.interp(d.decode_score * float(o),
                                          cal["x"], cal["p"]))
            elif score_mode == "obj":
                d.score = float(o)
            else:  # "mixed"
                d.score = float(d.score * o)
            d.cls = CLASSES[int(c.argmax())]
            d.cls_score = float(c.max())
            kept.append(d)
        if iou_mode:
            # refinement moves boxes after the decode's dedupe ran, so
            # multiple candidates of one element can collapse onto ~the GT
            # box: re-assert the near-identical contract (invariant 2,
            # IoU > 0.92 - nesting survives) before parents are derived.
            # Order is by predicted IoU (d.score), the ranking statistic.
            kept = dedupe(kept)
        dets = assign_parents(kept)
    return dets


def save_yolo_txt(dets, path, W: int, H: int) -> None:
    """Write predictions in YOLO txt form ("cls cx cy w h conf", normalized
    to the ORIGINAL image dims) so benchmark tooling can consume both models'
    outputs identically. Unclassified detections (no verifier loaded) get
    class -1. Boxes are clamped to the un-padded canvas."""
    from .synth import CLS_INDEX
    lines = []
    for d in dets:
        x0, y0 = max(0.0, d.box[0]), max(0.0, d.box[1])
        x1, y1 = min(float(W), d.box[2]), min(float(H), d.box[3])
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        ci = CLS_INDEX.get(d.cls, -1)
        lines.append(f"{ci} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                     f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f} {d.score:.4f}")
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


def load_models(ckpt: str, verifier_ckpt: str | None, device):
    ck = torch.load(ckpt, map_location=device)
    model = TinyGUIDetector(ck.get("arch", DEFAULT_ARCH)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    ver = None
    if verifier_ckpt and Path(verifier_ckpt).exists():
        vk = torch.load(verifier_ckpt, map_location=device)
        ver = VerifierV2(vk.get("arch", DEFAULT_ARCH),
                         objective=vk.get("objective", "binary"),
                         **(vk.get("ver_cfg") or {})).to(device)
        # binary-era checkpoints may lack the refinement head (never
        # applied for them); an objective="iou" checkpoint without it is
        # refused inside load_verifier_state
        load_verifier_state(ver, vk["model"])
        ver.eval()
    return model, ver


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument("--ckpt", default="runs/dense.pt")
    p.add_argument("--verifier", default="runs/verifier.pt")
    p.add_argument("--out", default="out/detections.png")
    p.add_argument("--json", default="out/detections.json")
    p.add_argument("--save-txt", default=None,
                   help="also write YOLO-format predictions to this path")
    p.add_argument("--thresholds", default=None,
                   help="tuned decode thresholds JSON (scripts/tune_decode.py)")
    p.add_argument("--obj-thresh", type=float, default=None,
                   help="verifier objectness gate; default per objective "
                        "(0.5 binary / 0.05 iou - see resolve_obj_thresh)")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    group_kw = {}
    if args.thresholds:
        from .grouping import load_decode_config
        group_kw = load_decode_config(args.thresholds)
    device = torch.device(args.device)
    model, ver = load_models(args.ckpt, args.verifier, device)
    img = Image.open(args.image)
    dets = detect(img, model, ver, device, obj_thresh=args.obj_thresh,
                  **group_kw)
    print(f"{len(dets)} detections")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    from .viz import overlay_detections
    overlay_detections(img, dets).save(args.out)
    with open(args.json, "w") as f:
        json.dump([dict(box=[round(v, 1) for v in d.box], score=round(d.score, 3),
                        source=d.source, cls=d.cls, parent=d.parent)
                   for d in dets], f, indent=1)
    if args.save_txt:
        Path(args.save_txt).parent.mkdir(parents=True, exist_ok=True)
        save_yolo_txt(dets, args.save_txt, img.width, img.height)
    print(f"wrote {args.out} and {args.json}"
          + (f" and {args.save_txt}" if args.save_txt else ""))


if __name__ == "__main__":
    main()
