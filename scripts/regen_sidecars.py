"""Re-materialize v2 GT sidecars (source_role + provenance) REUSING the
existing PNGs - no pixel re-encode. Writes to a PARALLEL ``gt_v2/`` subtree by
default so the released ``gt/`` stays pristine and the change is fully
reversible (PD4); pass --inplace to overwrite ``gt/`` once verified.

Resumable and seed-deterministic. The per-seed render config is read the same
way the deposit was written (scripts.gen_dataset.screen_config), so the boxes
match the deposited PNG (verified by scripts/verify_pixel_identity.py).

  # sample (this run):
  python scripts/regen_sidecars.py --data out/dataset100k --split val --limit 2000
  # full set (TODO author, ~40 min on many cores):
  python scripts/regen_sidecars.py --data out/dataset100k --procs $(nproc)
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guidet.synth import gen_screen                       # noqa: E402
from scripts.gen_dataset import sidecar, screen_config    # noqa: E402


def _one(job):
    data, split, seed, W, H, out_sub = job
    img_p = Path(data) / "images" / split / f"{seed:08d}.png"
    if not img_p.exists():
        return 0
    sc, nz = screen_config(seed, False, True)
    _, gt, t = gen_screen(W, H, seed=seed, scale=sc, nuisance=nz)
    gt_p = Path(data) / out_sub / split / f"{seed:08d}.json"
    gt_p.write_text(json.dumps(sidecar(gt, W, H, seed, sc, t)))
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="out/dataset100k")
    ap.add_argument("--split", choices=["train", "val", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="cap seeds per split")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--inplace", action="store_true",
                    help="overwrite gt/ instead of writing gt_v2/")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    out_sub = "gt" if a.inplace else "gt_v2"
    data = Path(a.data)
    splits = ["train", "val"] if a.split == "both" else [a.split]

    jobs = []
    for split in splits:
        (data / out_sub / split).mkdir(parents=True, exist_ok=True)
        imgs = sorted((data / "images" / split).glob("*.png"))
        seeds = [int(p.stem) for p in imgs]
        if a.limit:
            seeds = seeds[:a.limit]
        jobs += [(str(data), split, s, a.width, a.height, out_sub) for s in seeds]
    print(f"regenerating {len(jobs)} sidecars -> {data}/{out_sub}/ "
          f"({'IN-PLACE' if a.inplace else 'parallel, reversible'})")
    with Pool(a.procs) as p:
        n = sum(p.map(_one, jobs, chunksize=32))
    print(f"wrote {n} v2 sidecars")


if __name__ == "__main__":
    main()
