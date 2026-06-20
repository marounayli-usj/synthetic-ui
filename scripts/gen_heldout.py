"""Task 3 - generate the disjoint held-out EVALUATION regimes (eval-only; never
trained on). Each regime forces a controlled distribution shift and writes
PNG + v2 sidecar into out/<data>/heldout/<regime>/. Resumable.

Regimes (seed blocks from scripts/seed_allocation.py):
  archetype_held_out [2_000_000+] - forces one of the 12 archetypes added after
      the baseline's 16-archetype training snapshot (held out by construction).
  style_held_out     [2_100_000+] - forces legacy era + the extreme display
      scales (1.5x / 2.0x): unseen styling/density.
  language_held_out  [2_200_000+] - forces a non-Latin writing system where the
      host fonts allow (Cyrillic / Greek).

These probe generalization of EXISTING weights with INFERENCE only (no training).

  python scripts/gen_heldout.py --data out/dataset100k --n 50           # demo
  python scripts/gen_heldout.py --data out/dataset100k --n 500          # full
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guidet.synth import gen_screen                       # noqa: E402
from scripts.gen_dataset import sidecar, yolo_lines       # noqa: E402

# 12 archetypes added after the 16-archetype baseline snapshot
NEW_ARCHETYPES = ["spreadsheet", "mapapp", "conference", "social", "notesapp",
                  "codereview", "dbconsole", "helpdesk", "slides", "gantt",
                  "profilepage", "searchresults"]
REGIMES = {
    "archetype_held_out": 2_000_000,
    "style_held_out": 2_100_000,
    "language_held_out": 2_200_000,
}


def render(regime, seed, W, H):
    rng = random.Random(f"heldout/{regime}/{seed}")
    if regime == "archetype_held_out":
        arch = rng.choice(NEW_ARCHETYPES)
        return gen_screen(W, H, seed=seed, archetype=arch, nuisance=True)
    if regime == "style_held_out":
        sc = rng.choice([1.5, 2.0])
        return gen_screen(W, H, seed=seed, era="legacy", scale=sc, nuisance=True)
    if regime == "language_held_out":
        # force a non-Latin locale by retrying seeds until the sampled locale
        # is cyrillic/greek (host has no CJK/RTL fonts); bounded retries
        for k in range(40):
            img, gt, t = gen_screen(W, H, seed=seed * 97 + k, nuisance=True)
            if getattr(t, "locale", "latin") in ("cyrillic", "greek"):
                return img, gt, t
        return gen_screen(W, H, seed=seed, nuisance=True)
    raise ValueError(regime)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="out/dataset100k")
    ap.add_argument("--n", type=int, default=50, help="seeds per regime")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    a = ap.parse_args()
    root = Path(a.data) / "heldout"

    for regime, base in REGIMES.items():
        for sub in ("images", "labels", "gt"):
            (root / regime / sub).mkdir(parents=True, exist_ok=True)
        n = 0
        locales = {}
        for i in range(a.n):
            seed = base + i
            ip = root / regime / "images" / f"{seed:08d}.png"
            if ip.exists():
                continue
            img, gt, t = render(regime, seed, a.width, a.height)
            img.save(ip)
            (root / regime / "labels" / f"{seed:08d}.txt").write_text(
                "\n".join(yolo_lines(gt, a.width, a.height)) + "\n")
            (root / regime / "gt" / f"{seed:08d}.json").write_text(
                json.dumps(sidecar(gt, a.width, a.height, seed, t.scale, t)))
            locales[getattr(t, "locale", "?")] = locales.get(
                getattr(t, "locale", "?"), 0) + 1
            n += 1
        print(f"{regime}: wrote {n} screens  (locales: {locales})")
    # data.yaml shared with the parent build's class map
    print("done. Evaluate existing weights on these with INFERENCE only, e.g.:")
    print("  python -m guidet.eval --data out/dataset100k/heldout/"
          "archetype_held_out --split . --ckpt runs/headline3_dense.pt "
          "--verifier runs/headline4_verifier.pt --max-det 400 --device cuda")


if __name__ == "__main__":
    main()
