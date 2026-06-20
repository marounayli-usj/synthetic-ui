import numpy as np

from guidet.labels import make_targets
from guidet.synth import GT, gen_screen


def test_shapes_and_alignment():
    img, gt, _ = gen_screen(640, 480, seed=2)
    t = make_targets(gt, 640, 480, stride=4)
    assert t["tl"].shape == (120, 160)
    assert t["off"].shape == (4, 120, 160)
    # every bordered element leaves exact peaks and edge rows behind
    e = next(e for e in gt.el if e["border"])
    x0, y0, x1, y1 = e["box"]
    assert t["tl"][y0 // 4, x0 // 4] == 1.0
    assert t["eh"][y0 // 4, (x0 // 4 + x1 // 4) // 2] == 1.0
    # offsets reconstruct the exact full-res corner
    cy, cx = y0 // 4, x0 // 4
    assert abs((cx + t["off"][0, cy, cx]) * 4 - x0) < 1e-3
    assert (t["m"].sum() > 0) and (t["offmask"].sum() >= 2)


def test_partial_sides():
    """sides=(top,right,bottom,left) supervises only the drawn sides and
    never fabricates corners (invariant 4)."""
    gt = GT()
    gt.add("input", (100, 100, 300, 132), None, False,
           (False, False, True, False))
    t = make_targets(gt, 640, 480, stride=4)
    assert t["eh"][32, 25:75].sum() == 50          # bottom row written
    assert t["eh"].sum() == 50                     # ...and nothing else
    assert t["ev"].sum() == 0
    assert t["tl"].sum() == 0 and t["br"].sum() == 0
    assert t["offmask"].sum() == 0


def test_fully_borderless_untouched():
    gt = GT()
    gt.add("label", (100, 100, 300, 132), None, False)
    t = make_targets(gt, 640, 480, stride=4)
    assert t["eh"].sum() == 0 and t["ev"].sum() == 0
    assert t["tl"].sum() == 0 and t["br"].sum() == 0


def test_mx_hit_extent_and_bex_roundtrip():
    """mx fills the borderless box (m-convention raster); bex offsets snap
    the raster box back to the exact full-res GT box (Phase 2 channels)."""
    from guidet.grouping import bex_snap
    gt = GT()
    gt.add("button", (99, 100, 301, 133), None, False)
    t = make_targets(gt, 640, 480, stride=4)
    # raster: a=floor(100/4)=25, b=floor(101/4)=25, c=ceil(300/4)=75, d=ceil(132/4)=33
    assert t["mx"][25:33, 25:75].all()
    assert t["mx"].sum() == (33 - 25) * (75 - 25)
    raster_box = (25 * 4, 25 * 4, 75 * 4, 33 * 4)
    snapped = np.array(bex_snap(raster_box, t["bex"], 4))
    assert np.abs(snapped - np.array([99, 100, 301, 133])).max() < 1e-3
    # bordered / partial-sided elements never write mx or bex
    gt2 = GT()
    gt2.add("panel", (100, 100, 300, 200), None, True)
    gt2.add("input", (100, 250, 300, 282), None, False,
            (False, False, True, False))
    t2 = make_targets(gt2, 640, 480, stride=4)
    assert t2["mx"].sum() == 0 and t2["bexmask"].sum() == 0
