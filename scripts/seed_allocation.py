"""Task 3 - single-release seed allocation with named subsets and disjoint
held-out evaluation regimes. Documents ONE released build and writes the
allocation into the dataset manifest (additively). Verifies all blocks are
programmatically disjoint.

A "block" is a half-open integer seed range [lo, hi). Because every screen is a
deterministic function of its seed and the splits live in far-separated integer
ranges, disjointness of the ranges guarantees the splits cannot share a screen.

  python scripts/seed_allocation.py --data out/dataset100k --write
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Single released build = the 28-archetype 100k materialization.
# train_full / val_full are the released splits. The trained baselines were
# trained on baseline_train_subset and evaluated on val_in_distribution; those
# weights come from an EARLIER 16-archetype generator snapshot (see worklog D2),
# so the subset is documented by seed range + generator config_hash, not assumed
# to render pixel-identically across snapshots. The held-out regimes are
# eval-only seed blocks (generated, never trained on).
BLOCKS = {
    "train_full":            (0, 90_000),
    "val_full":              (1_000_000, 1_010_000),
    "baseline_train_subset": (0, 9_000),
    "val_in_distribution":   (1_000_000, 1_001_000),
    "archetype_held_out":    (2_000_000, 2_000_500),
    "style_held_out":        (2_100_000, 2_100_500),
    "language_held_out":     (2_200_000, 2_200_500),
}
# subset relationships that are intended (NOT required to be disjoint)
NESTED = [("baseline_train_subset", "train_full"),
          ("val_in_distribution", "val_full")]


def overlaps(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


def check_disjoint():
    """Every pair of blocks must be disjoint EXCEPT the documented nestings."""
    names = list(BLOCKS)
    problems = []
    for i, n in enumerate(names):
        for m in names[i + 1:]:
            if not overlaps(BLOCKS[n], BLOCKS[m]):
                continue
            # overlap is OK only if it is one of the intended nestings
            if (n, m) in NESTED or (m, n) in NESTED:
                # the smaller must be fully inside the larger
                small, big = ((n, m) if (n, m) in NESTED else (m, n))
                s, b = BLOCKS[small], BLOCKS[big]
                if not (b[0] <= s[0] and s[1] <= b[1]):
                    problems.append(f"{small} not fully nested in {big}")
            else:
                problems.append(f"unexpected overlap: {n} {BLOCKS[n]} & "
                                f"{m} {BLOCKS[m]}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="out/dataset100k")
    ap.add_argument("--write", action="store_true",
                    help="write the allocation into the dataset manifest")
    a = ap.parse_args()

    problems = check_disjoint()
    print("=== seed allocation (single released build) ===")
    for n, (lo, hi) in BLOCKS.items():
        nested = next((f" (nested in {big})" for s, big in NESTED if s == n), "")
        print(f"  {n:24} [{lo:>9}, {hi:>9})  n={hi - lo:>6}{nested}")
    print("\n=== disjointness check ===")
    if problems:
        for p in problems:
            print("  FAIL:", p)
    else:
        print("  PASS: all blocks pairwise disjoint except the documented "
              "nestings (baseline_train_subset ⊂ train_full, "
              "val_in_distribution ⊂ val_full)")

    if a.write:
        mp = Path(a.data) / "manifest.json"
        m = json.loads(mp.read_text()) if mp.exists() else {}
        m["seed_allocation"] = {
            "released_build": "28-archetype 100k",
            "blocks": {n: list(v) for n, v in BLOCKS.items()},
            "nested": NESTED,
            "note": ("baseline weights were trained on baseline_train_subset / "
                     "evaluated on val_in_distribution under an earlier "
                     "16-archetype generator snapshot; see config_hash in "
                     "per-screen provenance. held-out blocks are eval-only."),
        }
        mp.write_text(json.dumps(m, indent=1))
        print(f"\nwrote seed_allocation into {mp}")

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
