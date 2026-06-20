"""Generate a seed-sharded synthetic dataset on disk, in Ultralytics YOLO
layout, so any off-the-shelf detector trains on EXACTLY the same images and
boxes as TinyGUIDetector (the fair-comparison requirement).

Layout under --out:

    images/{train,val}/<seed>.png
    labels/{train,val}/<seed>.txt      YOLO: "cls cx cy w h" (normalized)
    gt/{train,val}/<seed>.json         full-fidelity GT sidecar
    data.yaml                          Ultralytics dataset config
    manifest.json                      args + seed ranges (reproducibility)

YOLO's label format cannot express border/sides/parent/content-ink, which our
dense supervision needs - the sidecar carries those. Both label files are
derived from the same in-memory GT, so the two consumers see identical boxes.

Per-image scale/nuisance are derived deterministically from the seed, so a
partially generated dataset is resumable and bit-identical across runs.

  python scripts/gen_dataset.py --out out/dataset500 --n 450 --n-val 50
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guidet.synth import (CLASSES, CLS_INDEX, SIDECAR_SCHEMA_VERSION,  # noqa: E402
                          gen_screen, screen_provenance)

SCALES = ((1.0, .45), (1.25, .20), (1.5, .20), (2.0, .15))  # mirrors data.py


def screen_config(seed: int, fixed_scale: bool, nuisance: bool):
    """Deterministic per-seed render config (resumable across runs)."""
    rng = random.Random(f"dataset/{seed}/cfg")
    sc = 1.0 if fixed_scale else rng.choices(
        [s for s, _ in SCALES], [p for _, p in SCALES])[0]
    return sc, nuisance


def yolo_lines(gt, W: int, H: int) -> list[str]:
    out = []
    for e in gt.el:
        x0, y0, x1, y1 = e["box"]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
        bw, bh = (x1 - x0) / W, (y1 - y0) / H
        out.append(f"{CLS_INDEX[e['cls']]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return out


def sidecar(gt, W: int, H: int, seed: int, scale: float, t=None) -> dict:
    """Full-fidelity GT sidecar. v2 (schema_version 2) adds, additively:
    per-element ``source_role`` and a screen-level ``provenance`` block. The
    pre-existing fields (id/cls/box/parent/border/sides/meta/content) are
    byte-unchanged, so v1 consumers keep working."""
    d = dict(
        schema_version=SIDECAR_SCHEMA_VERSION,
        seed=seed, width=W, height=H, scale=scale,
        el=[dict(id=e["id"], cls=e["cls"], box=list(e["box"]),
                 parent=e["parent"], border=e["border"],
                 sides=list(e["sides"]) if e["sides"] else None,
                 # fine-grained role behind the projected 13-class cls
                 source_role=e.get("source_role", e["cls"]),
                 # sidecar-only enrichment (text/state/interactive) for
                 # automation/accessibility consumers; labels/eval ignore it
                 meta=e.get("meta"))
            for e in gt.el],
        content=[list(b) for b in gt.content],
    )
    if t is not None:
        d["provenance"] = screen_provenance(t)
    return d


def write_one(out: Path, split: str, seed: int, W: int, H: int,
              fixed_scale: bool, nuisance: bool) -> bool:
    img_p = out / "images" / split / f"{seed:08d}.png"
    lab_p = out / "labels" / split / f"{seed:08d}.txt"
    gt_p = out / "gt" / split / f"{seed:08d}.json"
    if img_p.exists() and lab_p.exists() and gt_p.exists():
        return False  # resumable: already done
    sc, nz = screen_config(seed, fixed_scale, nuisance)
    img, gt, t = gen_screen(W, H, seed=seed, scale=sc, nuisance=nz)
    img.save(img_p)
    lab_p.write_text("\n".join(yolo_lines(gt, W, H)) + "\n")
    gt_p.write_text(json.dumps(sidecar(gt, W, H, seed, sc, t)))
    return True


def _worker(job) -> int:
    out, split, seeds, W, H, fixed_scale, nuisance = job
    n = 0
    for seed in seeds:
        n += write_one(Path(out), split, seed, W, H, fixed_scale, nuisance)
    return n


def generate(out: Path, n_train: int, n_val: int, seed0: int, W: int, H: int,
             fixed_scale: bool, nuisance: bool, procs: int) -> None:
    splits = {"train": range(seed0, seed0 + n_train),
              # val seeds live in a disjoint, far-away block by construction
              "val": range(seed0 + 1_000_000, seed0 + 1_000_000 + n_val)}
    for sub in ("images", "labels", "gt"):
        for split in splits:
            (out / sub / split).mkdir(parents=True, exist_ok=True)
    jobs = []
    for split, seeds in splits.items():
        seeds = list(seeds)
        chunk = max(1, len(seeds) // (procs * 4))
        jobs += [(str(out), split, seeds[i:i + chunk], W, H, fixed_scale,
                  nuisance) for i in range(0, len(seeds), chunk)]
    with Pool(procs) as p:
        done = sum(p.map(_worker, jobs))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\n"
        "train: images/train\nval: images/val\n"
        "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    (out / "manifest.json").write_text(json.dumps(dict(
        n_train=n_train, n_val=n_val, seed0=seed0, width=W, height=H,
        fixed_scale=fixed_scale, nuisance=nuisance, classes=CLASSES,
        train_seeds=[seed0, seed0 + n_train],
        val_seeds=[seed0 + 1_000_000, seed0 + 1_000_000 + n_val]), indent=1))
    print(f"wrote {done} new screens -> {out} "
          f"({n_train} train / {n_val} val incl. pre-existing)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="out/dataset500")
    ap.add_argument("--n", type=int, default=450, help="train screens")
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--fixed-scale", action="store_true",
                    help="disable per-image DPI scale sampling")
    ap.add_argument("--no-nuisance", action="store_true")
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    assert a.width % 16 == 0 and a.height % 16 == 0
    generate(Path(a.out), a.n, a.n_val, a.seed0, a.width, a.height,
             a.fixed_scale, not a.no_nuisance, a.procs)


if __name__ == "__main__":
    main()
