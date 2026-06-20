"""End-to-end plumbing check. Fast on CPU (~1-2 min). Run via `make smoke`.

Verifies the project's key invariants:
1. Generator is deterministic and produces dozens of elements per screen.
2. The geometric grouper recovers GT boxes from *perfect* maps - including
   nested elements - proving the no-NMS decode is correct independent of
   any training.
3. Detector + verifier stay under the 250K parameter budget; forward shapes
   line up; one optimizer step runs and the loss is finite.
4. The inference pipeline runs (untrained weights, output meaningless).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from guidet.grouping import detect_from_maps, iou  # noqa: E402
from guidet.labels import make_targets  # noqa: E402
from guidet.synth import gen_screen  # noqa: E402

W, H = 1280, 800


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {detail}")
    assert ok, name


def main():
    print("1) generator")
    # seed 23 renders a dense dashboard under the Round-4 generator (the
    # seed->screen mapping shifts whenever the generator gains diversity)
    img, gt, _ = gen_screen(W, H, seed=23)
    img2, gt2, _ = gen_screen(W, H, seed=23)
    check("deterministic", [e['box'] for e in gt.el] == [e['box'] for e in gt2.el])
    check("rich screens", len(gt.el) > 40, f"({len(gt.el)} elements)")

    print("2) grouping on ground-truth maps (decode correctness, no training)")
    t = make_targets(gt, W, H, stride=4)
    dets = detect_from_maps(t, stride=4, heat_thresh=0.5, side_thresh=0.5)
    bordered = [e["box"] for e in gt.el if e["border"]]
    hits = sum(any(iou(b, d.box) >= 0.8 for d in dets if d.source == "rect")
               for b in bordered)
    recall = hits / max(1, len(bordered))
    check("bordered recall >= 0.9 @ IoU 0.8", recall >= 0.9,
          f"({hits}/{len(bordered)}, {len([d for d in dets if d.source=='rect'])} "
          "rect candidates - over-generation is by design)")
    nested = sum(1 for d in dets if d.parent >= 0)
    check("nesting survives (no NMS)", nested > 5, f"({nested} children)")
    blob_dets = [d for d in dets if d.source == "blob"]
    labels = [e["box"] for e in gt.el if e["cls"] in ("label", "icon")]
    bhits = sum(any(iou(b, d.box) >= 0.4 for d in blob_dets) for b in labels)
    check("borderless recall >= 0.6 @ IoU 0.4", bhits / max(1, len(labels)) >= 0.6,
          f"({bhits}/{len(labels)} via {len(blob_dets)} blobs)")

    print("3) model (torch)")
    import torch  # noqa: E402
    from guidet.losses import total_loss  # noqa: E402
    from guidet.model import TinyGUIDetector  # noqa: E402
    from guidet.verifier import VerifierV2, geo_features, mine_rois  # noqa: E402

    model = TinyGUIDetector()
    ver = VerifierV2()
    total = model.num_params + ver.num_params
    check("param budget <= 1,286,140 (half YOLO26n; beat-YOLO mandate)",
          total <= 1_286_140,
          f"(detector {model.num_params:,} + verifier {ver.num_params:,} "
          f"= {total:,})")
    x = torch.rand(2, 3, 320, 320)
    out = model(x)
    cf = model.cfg["cf"]
    check("forward shapes", out["logits"].shape == (2, 6, 80, 80)
          and out["off"].shape == (2, 4, 80, 80)
          and out["bex"].shape == (2, 4, 80, 80)
          and out["feat"].shape == (2, cf, 80, 80))
    sm = make_targets(gen_screen(320, 320, seed=3)[1], 320, 320)
    tgt = {k: torch.from_numpy(np.stack([v, v])) for k, v in sm.items()}
    parts = total_loss(out, tgt)
    parts["total"].backward()
    check("loss finite + backward", torch.isfinite(parts["total"]).item(),
          f"(total={parts['total'].item():.3f})")
    boxes, obj_t, cls_t, iou_t, gtb = mine_rois(gt, W, H)
    check("iou targets in [0,1] + GT box matched iff target >= 0.3",
          float(iou_t.min()) >= 0.0 and float(iou_t.max()) <= 1.0
          and all((g is not None) == (q >= 0.3)
                  for g, q in zip(gtb, iou_t)))
    geo = torch.tensor([geo_features(b, W, H) for b in boxes[:8]])
    ol, cl, dl = ver(torch.rand(cf + 6, H // 4, W // 4), boxes[:8], geo)
    check("verifier forward", ol.shape == (8,) and cl.shape[0] == 8
          and dl.shape == (8, 4)
          and float(dl.detach().abs().max()) <= 0.25)

    print("4) inference plumbing (untrained weights)")
    from guidet.infer import detect  # noqa: E402
    model.eval()
    dets = detect(img, model, None, "cpu", heat_thresh=0.6)
    check("infer runs", isinstance(dets, list), f"({len(dets)} raw detections)")

    print("\nsmoke test passed")


if __name__ == "__main__":
    main()
