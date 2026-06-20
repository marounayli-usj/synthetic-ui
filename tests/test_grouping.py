from guidet.grouping import detect_from_maps, iou
from guidet.labels import make_targets
from guidet.synth import gen_screen


def test_gt_maps_roundtrip():
    """Perfect maps in -> all bordered GT boxes out, nesting intact (no NMS).
    Aggregated over several seeds so no single archetype dominates."""
    tot = hit = nested = 0
    for seed in (27, 31, 40, 52):
        img, gt, _ = gen_screen(1280, 800, seed=seed)
        t = make_targets(gt, 1280, 800, stride=4)
        dets = detect_from_maps(t, stride=4, heat_thresh=0.5)
        rects = [d for d in dets if d.source == "rect"]
        bordered = [e["box"] for e in gt.el if e["border"]]
        hit += sum(any(iou(b, d.box) >= 0.8 for d in rects) for b in bordered)
        tot += len(bordered)
        nested += sum(1 for d in dets if d.parent >= 0)
    assert hit / tot >= 0.9
    assert nested > 5


def test_gt_maps_roundtrip_scaled():
    """The DPI re-render knob must not break the decode contract."""
    img, gt, _ = gen_screen(1280, 800, seed=33, scale=2.0)
    t = make_targets(gt, 1280, 800, stride=4)
    rects = [d for d in detect_from_maps(t, stride=4, heat_thresh=0.5)
             if d.source == "rect"]
    bordered = [e["box"] for e in gt.el if e["border"]]
    hit = sum(any(iou(b, d.box) >= 0.8 for d in rects) for b in bordered)
    assert hit / max(1, len(bordered)) >= 0.9


def test_dedupe_keeps_nesting():
    from guidet.grouping import Detection, dedupe
    parent = Detection(box=(0, 0, 100, 100), score=1.0, source="rect")
    child = Detection(box=(10, 10, 60, 60), score=0.9, source="rect")
    dup = Detection(box=(1, 1, 100, 100), score=0.5, source="rect")
    kept = dedupe([parent, child, dup])
    assert len(kept) == 2  # duplicate removed, nested child kept


# ------------------- zero-param decode extension (design_decode.md, Phase 1) --
def test_sided_proposal_underline():
    """A bottom-only drawn side (underline input) + centered ink above must
    yield a source=="sided" proposal via ink-band reflection."""
    from guidet.synth import GT
    gt = GT()
    gt.add("input", (100, 100, 300, 132), None, False,
           (False, False, True, False))
    gt.ink((108, 110, 250, 122))
    t = make_targets(gt, 640, 480, stride=4)
    dets = detect_from_maps(t, stride=4)
    sided = [d for d in dets if d.source == "sided"]
    assert sided, "no sided proposal emitted"
    best = max(iou((100, 100, 300, 132), d.box) for d in sided)
    assert best >= 0.75  # centered ink -> reflection recovers y0 exactly
    assert all(d.score <= 0.5 for d in sided)  # score cap (load-bearing)


def test_band_proposals_hit_targets():
    """Rows inside a bordered container -> band proposals; a single-row tab
    strip -> cell_strip proposals on each tab."""
    from guidet.synth import GT
    gt = GT()
    gt.add("panel", (100, 100, 400, 340), None, True)        # container
    for y in (135, 205, 275):                                # 3 ink rows
        gt.ink((120, y, 360, y + 20))
    gt.add("panel", (100, 400, 460, 440), None, True)        # tab strip
    for x in (130, 250, 370):                                # 3 tab labels
        gt.ink((x, 412, x + 60, 428))
    t = make_targets(gt, 640, 480, stride=4)
    dets = detect_from_maps(t, stride=4)
    bands = [d for d in dets if d.source == "band"]
    rows = [(100, 110, 400, 180), (100, 180, 400, 250), (100, 250, 400, 320)]
    for r in rows:
        assert max((iou(r, d.box) for d in bands), default=0.0) >= 0.5, r
    strips = [d for d in dets if d.source == "cell_strip"]
    tabs = [(100, 400, 220, 440), (220, 400, 340, 440), (340, 400, 460, 440)]
    for tb in tabs:
        assert max((iou(tb, d.box) for d in strips), default=0.0) >= 0.5, tb


def test_corner_claimed_runs_skipped():
    """A bordered box's top/bottom edge rows carry corner peaks and must
    produce zero sided proposals (the corner filter works)."""
    from guidet.synth import GT
    gt = GT()
    gt.add("panel", (100, 100, 400, 300), None, True)
    t = make_targets(gt, 640, 480, stride=4)
    dets = detect_from_maps(t, stride=4)
    assert not [d for d in dets if d.source == "sided"]


def test_proposals_never_displace_rects():
    """Guards the score cap: on GT maps of a nested scene every bordered GT
    box must still be matched at IoU >= 0.9 by a source=="rect" detection
    AFTER dedupe with proposals enabled (round-trip contract, invariant 5)."""
    for seed in (27, 31):
        img, gt, _ = gen_screen(1280, 800, seed=seed)
        t = make_targets(gt, 1280, 800, stride=4)
        dets = detect_from_maps(t, stride=4, propose=True)
        rects = [d for d in dets if d.source == "rect"]
        for e in gt.el:
            if not e["border"]:
                continue
            assert any(iou(e["box"], d.box) >= 0.9 for d in rects), \
                (seed, e["id"], e["cls"])


def test_decode_ceiling_extended():
    """GT-maps recall ceiling with the extension (mandate gate, Phase 1):
    overall recall@.5 >= 0.95 and partial-sided recall@.5 >= 0.60 on a fixed
    seed set."""
    hit = {"overall": 0, "partial": 0}
    tot = {"overall": 0, "partial": 0}
    for seed in range(3000, 3030):
        img, gt, _ = gen_screen(1280, 800, seed=seed)
        t = make_targets(gt, 1280, 800, stride=4)
        dets = detect_from_maps(t, stride=4)
        boxes = [d.box for d in dets]
        for e in gt.el:
            ok = any(iou(e["box"], b) >= 0.5 for b in boxes)
            tot["overall"] += 1
            hit["overall"] += ok
            if not e["border"] and e.get("sides"):
                tot["partial"] += 1
                hit["partial"] += ok
    assert tot["partial"] >= 10, "seed set lost its partial-sided population"
    assert hit["overall"] / tot["overall"] >= 0.95, hit
    assert hit["partial"] / tot["partial"] >= 0.60, hit


def test_decode_ceiling_bex_at_iou90():
    """GT-maps ceiling with the bex/mx channels applied (mandate gate,
    Phase 2): overall recall@.9 >= 0.80 and borderless@.9 >= 0.80 - the
    blob sub-cell snap must lift borderless boxes off the 4px lattice."""
    hit = {"overall": 0, "borderless": 0}
    tot = {"overall": 0, "borderless": 0}
    for seed in range(3000, 3030):
        img, gt, _ = gen_screen(1280, 800, seed=seed)
        t = make_targets(gt, 1280, 800, stride=4)
        dets = detect_from_maps(t, stride=4)
        boxes = [d.box for d in dets]
        for e in gt.el:
            ok = any(iou(e["box"], b) >= 0.9 for b in boxes)
            tot["overall"] += 1
            hit["overall"] += ok
            if not e["border"] and not e.get("sides"):
                tot["borderless"] += 1
                hit["borderless"] += ok
    assert hit["overall"] / tot["overall"] >= 0.80, hit
    assert hit["borderless"] / tot["borderless"] >= 0.80, hit
