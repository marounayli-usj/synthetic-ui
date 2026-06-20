from guidet.synth import ARCHETYPES, CLASSES, FONT_POOL, gen_screen


def test_font_pool_loaded():
    # text metrics are training signal; a bitmap-font fallback would silently
    # poison the data, so the pool must be real TrueType fonts
    assert FONT_POOL, "no TrueType fonts found (synth should have raised)"


def test_deterministic():
    _, a, _ = gen_screen(640, 480, seed=5)
    _, b, _ = gen_screen(640, 480, seed=5)
    assert [e["box"] for e in a.el] == [e["box"] for e in b.el]


def test_deterministic_scaled_and_nuisance():
    ia, a, _ = gen_screen(640, 480, seed=9, scale=1.5, nuisance=True)
    ib, b, _ = gen_screen(640, 480, seed=9, scale=1.5, nuisance=True)
    assert [e["box"] for e in a.el] == [e["box"] for e in b.el]
    assert ia.tobytes() == ib.tobytes()
    # nuisance degrades pixels only; GT is fixed before it runs
    _, c, _ = gen_screen(640, 480, seed=9, scale=1.5, nuisance=False)
    assert [e["box"] for e in a.el] == [e["box"] for e in c.el]


def test_boxes_valid_all_archetypes():
    for name, _, _ in ARCHETYPES:
        for seed in (27, 91):
            img, gt, _ = gen_screen(1280, 800, seed=seed, archetype=name)
            assert len(gt.el) > 3, name
            for e in gt.el:
                x0, y0, x1, y1 = e["box"]
                assert x1 > x0 and y1 > y0
                assert e["cls"] in CLASSES
                assert e["parent"] is None or 0 <= e["parent"] < e["id"]
                if e["sides"] is not None:
                    assert not e["border"], "sides only on partial borders"
                    assert len(e["sides"]) == 4 and any(e["sides"])


def test_boxes_valid():
    # force a dense archetype (the seed->archetype map shifts as archetypes
    # are added; this checks a typical rich screen, the all-archetypes test
    # covers the rest at >3 elements)
    img, gt, _ = gen_screen(1280, 800, seed=27, archetype="dashboard")
    assert len(gt.el) > 30
    for e in gt.el:
        x0, y0, x1, y1 = e["box"]
        assert x1 > x0 and y1 > y0
        assert e["cls"] in CLASSES
        assert e["parent"] is None or 0 <= e["parent"] < e["id"]


def test_borders_are_visible():
    """No border=True element may have a pixel-identical boundary (that would
    fabricate corner/edge supervision - invariant 4). Faint hairlines are
    fine; zero contrast is not."""
    import numpy as np
    for seed in range(25):
        img, gt, _ = gen_screen(1280, 800, seed=seed)
        a = np.asarray(img, np.int16)
        H, W = a.shape[:2]
        for e in gt.el:
            if not e["border"]:
                continue
            x0, y0, x1, y1 = e["box"]
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            mx0, mx1 = x0 + (x1 - x0) // 3, x1 - (x1 - x0) // 3
            my0, my1 = y0 + (y1 - y0) // 3, y1 - (y1 - y0) // 3
            peak = 0.0
            for out_b, in_b in (
                ((y0 - 2, y0, mx0, mx1), (y0, y0 + 2, mx0, mx1)),
                ((y1, y1 + 2, mx0, mx1), (y1 - 2, y1, mx0, mx1)),
                ((my0, my1, x0 - 2, x0), (my0, my1, x0, x0 + 2)),
                ((my0, my1, x1, x1 + 2), (my0, my1, x1 - 2, x1)),
            ):
                oy0, oy1, ox0, ox1 = out_b
                iy0, iy1, ix0, ix1 = in_b
                if oy0 < 0 or ox0 < 0 or oy1 > H or ox1 > W:
                    continue
                o = a[oy0:oy1, ox0:ox1].astype(float)
                n = a[iy0:iy1, ix0:ix1].astype(float)
                if o.size and n.size and o.shape == n.shape:
                    peak = max(peak, float(np.abs(o - n).max()))
            assert peak >= 2, (seed, e["id"], e["cls"], e["box"])


def test_legacy_era_roundtrip_and_visible():
    """Legacy-era screens (square bevel chrome) keep the GT round-trip and
    visible-border guarantees: every border=True element is recovered from
    perfect maps at IoU 0.8, and no boundary is pixel-identical."""
    import numpy as np

    from guidet.grouping import detect_from_maps, iou
    from guidet.labels import make_targets

    for seed in (3, 11, 27):
        img, gt, t = gen_screen(1280, 800, seed=seed, era="legacy")
        assert t.era == "legacy" and t.radius == 0
        tgt = make_targets(gt, 1280, 800, stride=4)
        rects = [d for d in detect_from_maps(tgt, stride=4, heat_thresh=0.5)
                 if d.source == "rect"]
        a = np.asarray(img, np.int16)
        H, W = a.shape[:2]
        for e in gt.el:
            if not e["border"]:
                continue
            assert any(iou(e["box"], d.box) >= 0.8 for d in rects), \
                (seed, e["id"], e["cls"], e["box"])
            x0, y0, x1, y1 = e["box"]
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            mx0, mx1 = x0 + (x1 - x0) // 3, x1 - (x1 - x0) // 3
            my0, my1 = y0 + (y1 - y0) // 3, y1 - (y1 - y0) // 3
            peak = 0.0
            for out_b, in_b in (
                ((y0 - 2, y0, mx0, mx1), (y0, y0 + 2, mx0, mx1)),
                ((y1, y1 + 2, mx0, mx1), (y1 - 2, y1, mx0, mx1)),
                ((my0, my1, x0 - 2, x0), (my0, my1, x0, x0 + 2)),
                ((my0, my1, x1, x1 + 2), (my0, my1, x1 - 2, x1)),
            ):
                oy0, oy1, ox0, ox1 = out_b
                iy0, iy1, ix0, ix1 = in_b
                if oy0 < 0 or ox0 < 0 or oy1 > H or ox1 > W:
                    continue
                o = a[oy0:oy1, ox0:ox1].astype(float)
                n = a[iy0:iy1, ix0:ix1].astype(float)
                if o.size and n.size and o.shape == n.shape:
                    peak = max(peak, float(np.abs(o - n).max()))
            assert peak >= 2, (seed, e["id"], e["cls"], e["box"])


def test_nesting_depth():
    """split() group containers + inner wells must produce parent chains
    deeper than the old 2-level forest, at least somewhere."""
    best = 0
    for seed in range(20):
        _, gt, _ = gen_screen(1280, 800, seed=seed, archetype="dashboard")
        for e in gt.el:
            depth, p = 0, e["parent"]
            while p is not None:
                depth += 1
                p = gt.el[p]["parent"]
            best = max(best, depth)
    assert best >= 3, f"max parent depth {best}"
