"""PD2 gate: prove the sidecar-enrichment changes did NOT alter rendered pixels.

For a sample of seeds spanning the released build, re-render with the current
generator and compare against the deposited PNG, two ways:
  (1) decoded-pixel equality  (the meaningful "pixels unchanged" test)
  (2) PNG-file-byte equality   (stricter; same env should re-encode identically)

If the deposited images are absent, fall back to self-consistency: render each
seed twice and require byte-identity (determinism), and emit the at-scale TODO.

  python scripts/verify_pixel_identity.py --data out/dataset100k --n 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                    # noqa: E402
from PIL import Image                                 # noqa: E402

from guidet.synth import gen_screen                   # noqa: E402
from scripts.gen_dataset import screen_config         # noqa: E402


def render(seed, W, H):
    sc, nz = screen_config(seed, False, True)
    img, _, _ = gen_screen(W, H, seed=seed, scale=sc, nuisance=nz)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="out/dataset100k")
    ap.add_argument("--n", type=int, default=200, help="seeds per split")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    a = ap.parse_args()
    root = Path(a.data)

    # sample seeds spread across each split's range (from manifest if present)
    import json
    mf = root / "manifest.json"
    if mf.exists():
        m = json.loads(mf.read_text())
        tr = range(m["seed0"], m["seed0"] + m["n_train"])
        va = range(m["seed0"] + 1_000_000, m["seed0"] + 1_000_000 + m["n_val"])
    else:
        tr, va = range(0, 90000), range(1_000_000, 1_010_000)

    def spread(r, k):
        r = list(r)
        if len(r) <= k:
            return r
        step = len(r) // k
        return r[::step][:k]

    px_mismatch = byte_mismatch = checked = present = det_checked = det_fail = 0
    for split, seeds in (("train", spread(tr, a.n)), ("val", spread(va, a.n))):
        for seed in seeds:
            f = root / "images" / split / f"{seed:08d}.png"
            img = render(seed, a.width, a.height)
            if f.exists():
                present += 1
                checked += 1
                ref = Image.open(f).convert("RGB")
                if np.asarray(ref).shape != np.asarray(img).shape or \
                        not np.array_equal(np.asarray(ref), np.asarray(img)):
                    px_mismatch += 1
                    print(f"PIXEL MISMATCH {split}/{seed:08d}")
                # PNG byte equality (re-encode current img to compare)
                import io
                buf = io.BytesIO(); img.save(buf, "PNG")
                if buf.getvalue() != f.read_bytes():
                    byte_mismatch += 1
            else:
                # determinism fallback: render twice, require identity
                img2 = render(seed, a.width, a.height)
                det_checked += 1
                if not np.array_equal(np.asarray(img), np.asarray(img2)):
                    det_fail += 1
                    print(f"NONDETERMINISTIC {split}/{seed:08d}")

    print("\n=== pixel-identity report ===")
    if present:
        print(f"deposited images compared: {checked}")
        print(f"decoded-pixel mismatches:  {px_mismatch}  (MUST be 0 - PD2)")
        print(f"PNG-byte mismatches:       {byte_mismatch}  (informational)")
        ok = px_mismatch == 0
    else:
        print(f"deposited images ABSENT - ran determinism fallback on "
              f"{det_checked} seeds, {det_fail} non-deterministic")
        print("TODO(author): materialize the full set, then re-run with the "
              "deposited images present to prove byte-identity at scale:")
        print("  python scripts/gen_dataset.py --out out/dataset100k --n 90000 "
              "--n-val 10000 --procs $(nproc)")
        ok = det_fail == 0
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
