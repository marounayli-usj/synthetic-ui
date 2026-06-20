"""Validate GT sidecars against the versioned schema (guidet/sidecar_schema).

Two modes:
  * --dir out/dataset100k/gt   validate a sample of sidecars already on disk
  * --gen N                     generate N fresh sidecars (seeds 0..N-1) and
                                validate them (no disk dataset required)

  python scripts/validate_sidecar.py --gen 50
  python scripts/validate_sidecar.py --dir out/dataset100k/gt --sample 500
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guidet.sidecar_schema import validate          # noqa: E402
from guidet.synth import gen_screen                  # noqa: E402
from scripts.gen_dataset import sidecar, screen_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", help="root containing gt/<split>/<seed>.json")
    ap.add_argument("--gen", type=int, default=0,
                    help="generate+validate N fresh sidecars (seeds 0..N-1)")
    ap.add_argument("--sample", type=int, default=500,
                    help="max sidecars to validate from --dir")
    a = ap.parse_args()

    bad = 0
    n = 0
    if a.gen:
        for seed in range(a.gen):
            sc, nz = screen_config(seed, False, True)
            _, gt, t = gen_screen(1280, 800, seed=seed, scale=sc, nuisance=nz)
            obj = sidecar(gt, 1280, 800, seed, sc, t)
            errs = validate(obj)
            n += 1
            if errs:
                bad += 1
                print(f"FAIL seed {seed}: {errs[:3]}")
    if a.dir:
        files = sorted(Path(a.dir).rglob("*.json"))
        if len(files) > a.sample:
            files = random.Random(0).sample(files, a.sample)
        for f in files:
            try:
                obj = json.loads(f.read_text())
            except Exception as e:
                bad += 1
                print(f"FAIL {f}: unreadable ({e})")
                continue
            n += 1
            # on-disk v1 sidecars (no schema_version) are reported, not failed
            if obj.get("schema_version") != 2:
                print(f"SKIP {f.name}: schema_version="
                      f"{obj.get('schema_version')} (pre-v2)")
                continue
            errs = validate(obj)
            if errs:
                bad += 1
                print(f"FAIL {f.name}: {errs[:3]}")

    print(f"\nvalidated {n} sidecars, {bad} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
