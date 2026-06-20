"""Regenerate the synthetic-data showcase images into out/.

  python scripts/demo_data.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw  # noqa: E402

from guidet.labels import make_targets  # noqa: E402
from guidet.synth import gen_screen, load_font  # noqa: E402
from guidet.viz import (CAP_FONT, corners_rgb, legend, map_rgb,  # noqa: E402
                        overlay_gt, panelize)

OUT = Path(__file__).resolve().parents[1] / "out"
OUT.mkdir(exist_ok=True)
GUT = 14


def variety_sheet():
    shots = [gen_screen(seed=s, force_dark=(i == 1))[0]
             for i, s in enumerate([101, 102, 103, 104])]
    pw = 620
    ph = int(800 * pw / 1280)
    sheet = Image.new("RGB", (2 * pw + 3 * GUT, 2 * ph + 3 * GUT + 56),
                      (246, 246, 246))
    for i, s in enumerate(shots):
        x = GUT + (i % 2) * (pw + GUT)
        y = GUT + (i // 2) * (ph + GUT)
        sheet.paste(s.resize((pw, ph)), (x, y))
    ImageDraw.Draw(sheet).text(
        (GUT, 2 * ph + 3 * GUT + 8),
        "Four draws from the generator (seeds 101-104; one forced dark mode). "
        "Layout tree, theme, widgets, and text are all sampled.",
        font=CAP_FONT, fill=(40, 40, 40))
    sheet.save(OUT / "synthetic_screens.png")


def labels_demo(seed=27):
    img, gt, _ = gen_screen(seed=seed)
    t = make_targets(gt, img.width, img.height, stride=1, sigma=2.0)
    big, small = 614, 300
    canvas = Image.new("RGB", (2 * big + 3 * GUT, 920), (246, 246, 246))
    h1 = panelize(canvas, img, GUT, GUT, big, f"Rendered screenshot (seed {seed})")
    panelize(canvas, overlay_gt(img, gt), 2 * GUT + big, GUT, big,
             f"Ground-truth boxes, free: {len(gt.el)} elements, "
             "classes + parents known")
    y_l = legend(canvas, GUT, GUT + h1 + 2)
    y2 = y_l + 10
    f13 = load_font(13)
    caps = ["Vertical edges (drawn borders only)", "Horizontal edges",
            "Corners (TL teal, BR orange)", "Content mask (text + icon ink)"]
    ims = [map_rgb(t["ev"], (180, 30, 30)), map_rgb(t["eh"], (30, 60, 180)),
           corners_rgb(t["tl"], t["br"]), map_rgb(t["m"], (60, 60, 60))]
    for i, (im, cap) in enumerate(zip(ims, caps)):
        panelize(canvas, im, GUT + i * (small + GUT), y2, small, cap, font=f13)
    h2 = int(img.height * small / img.width)
    canvas.crop((0, 0, canvas.width, y2 + h2 + 34)).save(OUT / "labels_demo.png")


def throughput(n=60):
    t0 = time.time()
    tot = 0
    for s in range(n):
        im, g, _ = gen_screen(seed=1000 + s)
        make_targets(g, im.width, im.height, stride=4)
        tot += len(g.el)
    dt = time.time() - t0
    print(f"{n} screens with stride-4 labels in {dt:.1f}s "
          f"({n / dt:.1f}/s, single core), avg {tot / n:.0f} elements/screen")


if __name__ == "__main__":
    variety_sheet()
    labels_demo()
    throughput()
    print(f"wrote {OUT}/synthetic_screens.png and {OUT}/labels_demo.png")
