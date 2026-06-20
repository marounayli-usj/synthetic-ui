"""Forensic diagnostic of the independent audit's 'spatial_misalignment' flag.

Background
----------
``scripts/independent_audit.py`` flags a claimed boundary side as
``spatial_misalignment`` when the STRONGEST measured luminance step in a
``+/-LOCALISE_SEARCH`` (=4) px band around the registered coordinate does NOT
sit at the registered coordinate (displacement ``> DISPLACE_FAIL`` = 2 px). On
the full 10,000-screen val split that is ~4.18% of claimed sides.

That statistic does NOT measure displacement of the registered edge. It fails
whenever a *competing* edge nearby is stronger than the (real, present) edge at
the registered coordinate -- the far side of a 2px stroke, a neighbouring
separator / zebra / grid line, a drop shadow, or a rounded-corner zone. Because
the released boxes are the exact paint coordinates by construction, true
displacement should be rare. This script measures the question properly:

  (1) AT-COORDINATE PASS RATE (property ii, pixel-alignment). For every claimed
      side, test whether a luminance step >= TAU is present AT the registered
      coordinate itself (within +/-1 px), over >= PASS_FRAC of the
      corner-trimmed side length -- i.e. measure the step ACROSS the registered
      edge line, NOT the strongest step in a +/-2px search. Reported over all
      claimed sides and restricted to the independent_audit-flagged subset.

  (2) FORENSIC CATEGORIZATION of the flagged ~4.18% into buckets:
        (a) GENUINE DISPLACEMENT   -- no step >= TAU at the registered coord
                                      (+/-1px) at all (fails test 1).
        (b) THICK / MULTI / ROUND  -- edge IS at the coord, but a stronger one
                                      sits within +/-2px consistent with a
                                      >=2px stroke, OR the side is inside the
                                      rounded-corner zone.
        (c) NEIGHBOUR / SHADOW     -- edge at the coord, and the stronger
                                      competing edge aligns with a DIFFERENT
                                      element's nearby box edge (separator /
                                      zebra / sibling), OR a soft monotone
                                      shadow gradient sits in the band.
        (d) NUISANCE ARTIFACT      -- the screen had a capture nuisance and the
                                      side PASSES on the clean re-render but
                                      FAILS on the released post-nuisance pixels.
        (e) BOX BEYOND INK         -- a borderless/text element whose box
                                      legitimately extends past the visible ink
                                      (padding), so no strong edge is expected.
      Precedence: a, then d, then b, then c, then e, remainder = 'other'.

  (3) EXPORT a stratified sample (~200-300) of flagged sides as labelled
      overlay crops + an adjudication CSV template for a human spot-check.

INDEPENDENCE NOTE
-----------------
``scripts/independent_audit.py`` deliberately imports NOTHING from
``guidet.synth``. This diagnostic preserves that for the MAIN passes (tests 1
and 2 a/b/c/e read only the released PNG + released boxes). The SINGLE
exception is bucket (d): to decide whether a failure is caused by the capture
nuisance we re-render the CLEAN (nuisance=False) screen via
``guidet.synth.gen_screen`` and re-run the at-coordinate test on those clean
pixels. This is acceptable for a DIAGNOSTIC (it does not feed the released
deposit or the main audit) and is documented here and at the call site.

Run
---
    python scripts/audit_misalignment_diag.py                # full 10k val
    python scripts/audit_misalignment_diag.py --limit 500    # quick subset
    python scripts/audit_misalignment_diag.py --crop-n 300   # # of crops
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw

# ---- conventions copied EXACTLY from scripts/independent_audit.py -----------
BAND_HALF = 2          # +/- px band for the strongest-step search (test in audit)
TAU_LUM = 8.0          # luminance step (0..255) that counts as a visible step
PASS_FRAC = 0.5        # >= this fraction of the side length must show the step
CORNER_TRIM = 2        # px trimmed at each end of a side (AA / true corner)
ROUND_FRAC = 0.18      # extra corner-zone trim = ROUND_FRAC*min(w,h), capped
ROUND_CAP = 12         # px cap on the rounded-corner trim
MIN_SIDE_LEN = 8       # px: sides shorter than this (after trim) are not scored
LOCALISE_SEARCH = 4    # px search radius used by the audit's displacement test
DISPLACE_FAIL = 2      # px: audit flags spatial_misalignment when |disp| > this

# ---- diagnostic-only knobs --------------------------------------------------
AT_COORD_HALF = 1      # +/- px: the at-coordinate step is the best |step| over
                       # the registered edge line and its +/-1px neighbours
NEIGHBOUR_TOL = 1      # px: a competing edge "aligns with" another box edge if
                       # within this many px of that box coordinate
SHADOW_MONO_FRAC = 0.85  # band is a soft shadow if the cross-band profile is
                         # (near-)monotone over >= this fraction of columns
PAD_INK_FRAC = 0.30    # box-beyond-ink: registered side is >= this fraction of
                       # the box half-extent away from the nearest ink pixel

BORDERLESS_PAD_CLASSES = {"label", "icon"}


def luminance(rgb: np.ndarray) -> np.ndarray:
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    return 0.299 * r + 0.587 * g + 0.114 * b


def corner_trim(w: int, h: int) -> int:
    return CORNER_TRIM + min(ROUND_CAP, int(ROUND_FRAC * min(w, h)))


def claimed_sides(e) -> list:
    if e.get("border"):
        return ["top", "right", "bottom", "left"]
    s = e.get("sides")
    if s:
        names = ("top", "right", "bottom", "left")
        return [nm for nm, on in zip(names, s) if on]
    return []


def _side_geometry(box, side, trim, H, W):
    """Return (orientation, edge_coord, a, b) where orientation is 'h' (a
    top/bottom edge -> edge is a ROW at y=edge_coord, spanning columns [a,b))
    or 'v' (left/right edge -> COLUMN at x=edge_coord, spanning rows [a,b)).
    Returns None if the side is unmeasurable (off-image band / too short)."""
    x0, y0, x1, y1 = box
    if side in ("top", "bottom"):
        ey = y0 if side == "top" else y1
        if ey - BAND_HALF < 0 or ey + BAND_HALF > H:
            return None
        a, b = x0 + trim, x1 - trim
        if b - a < MIN_SIDE_LEN:
            return None
        return ("h", ey, a, b)
    else:
        ex = x0 if side == "left" else x1
        if ex - BAND_HALF < 0 or ex + BAND_HALF > W:
            return None
        a, b = y0 + trim, y1 - trim
        if b - a < MIN_SIDE_LEN:
            return None
        return ("v", ex, a, b)


def _step_across_line(L, orient, coord, a, b):
    """Mean |L[coord] - L[coord-1]| across a single edge line (per-pixel
    absolute step), AND the length-weighted pass fraction (fraction of the side
    length where the across-line step reaches TAU). The edge line at `coord`
    separates index coord-1 (outside) from coord (inside) -- the same exclusive
    convention the audit uses. Returns (pass_frac, mean_step)."""
    if orient == "h":
        if coord - 1 < 0 or coord >= L.shape[0]:
            return None, None
        d = np.abs(L[coord, a:b] - L[coord - 1, a:b])
    else:
        if coord - 1 < 0 or coord >= L.shape[1]:
            return None, None
        d = np.abs(L[a:b, coord] - L[a:b, coord - 1])
    if d.size == 0:
        return None, None
    return float((d >= TAU_LUM).mean()), float(d.mean())


def at_coordinate_pass(L, box, side, trim):
    """Test (1): is a luminance step >= TAU present AT the registered coordinate
    (within +/-AT_COORD_HALF px) over >= PASS_FRAC of the corner-trimmed side?

    We take, for each registered edge line in {coord-1, coord, coord+1}, the
    across-line step, and keep the BEST pass-fraction among them (the registered
    coordinate +/-1px -- NOT a +/-2px strongest-edge search). Returns
    (passed: bool, best_frac, best_offset) or (None, None, None) if unmeasurable.
    """
    H, W = L.shape
    g = _side_geometry(box, side, trim, H, W)
    if g is None:
        return None, None, None
    orient, coord, a, b = g
    best_frac, best_off = -1.0, 0
    for off in range(-AT_COORD_HALF, AT_COORD_HALF + 1):
        frac, _ = _step_across_line(L, orient, coord + off, a, b)
        if frac is None:
            continue
        if frac > best_frac:
            best_frac, best_off = frac, off
    if best_frac < 0:
        return None, None, None
    return (best_frac >= PASS_FRAC), best_frac, best_off


def audit_displacement(L, box, side, trim):
    """Reproduce the audit's edge_localisation: signed displacement (px) of the
    strongest mean-|step| line in +/-LOCALISE_SEARCH from the registered coord.
    Returns (disp, profile) where profile is {offset: mean_step} over the search
    window. None if unmeasurable."""
    H, W = L.shape
    g = _side_geometry(box, side, trim, H, W)
    if g is None:
        return None, None
    orient, coord, a, b = g
    best, best_d, prof = -1.0, None, {}
    for d in range(-LOCALISE_SEARCH, LOCALISE_SEARCH + 1):
        c = coord + d
        if orient == "h":
            if c - 1 < 0 or c + 1 > H:
                continue
            step = float(np.abs(L[c, a:b] - L[c - 1, a:b]).mean())
        else:
            if c - 1 < 0 or c + 1 > W:
                continue
            step = float(np.abs(L[a:b, c] - L[a:b, c - 1]).mean())
        prof[d] = step
        if step > best:
            best, best_d = step, d
    return best_d, prof


# ------------------------------------------------------------------ bucket logic
def is_flagged(L, box, side, trim):
    """Does the AUDIT flag this side as spatial_misalignment? Mirrors the audit:
    the side first passes the audit's +/-2px-band length-weighted luminance
    visibility test (so it is a *visible* side), AND its strongest-edge
    displacement exceeds DISPLACE_FAIL. We re-derive both here from pixels so
    this diagnostic is self-contained and reads only the released PNG."""
    # audit visibility test (band, length-weighted) -- copied from the audit
    x0, y0, x1, y1 = box
    H, W = L.shape
    if side in ("top", "bottom"):
        ey = y0 if side == "top" else y1
        if ey - BAND_HALF < 0 or ey + BAND_HALF > H:
            return False
        xa, xb = x0 + trim, x1 - trim
        if xb - xa < MIN_SIDE_LEN:
            return False
        out = L[ey - BAND_HALF:ey, xa:xb]
        inn = L[ey:ey + BAND_HALF, xa:xb]
        steps = np.abs(inn.max(0) - out.min(0))
        steps = np.maximum(steps, np.abs(out.max(0) - inn.min(0)))
    else:
        ex = x0 if side == "left" else x1
        if ex - BAND_HALF < 0 or ex + BAND_HALF > W:
            return False
        ya, yb = y0 + trim, y1 - trim
        if yb - ya < MIN_SIDE_LEN:
            return False
        out = L[ya:yb, ex - BAND_HALF:ex]
        inn = L[ya:yb, ex:ex + BAND_HALF]
        steps = np.abs(inn.max(1) - out.min(1))
        steps = np.maximum(steps, np.abs(out.max(1) - inn.min(1)))
    if steps.size == 0:
        return False
    lum_pass = float((steps >= TAU_LUM).mean()) >= PASS_FRAC
    if not lum_pass:
        return False  # audit calls this confirmed_invisible / chroma, not spatial
    disp, _ = audit_displacement(L, box, side, trim)
    return disp is not None and abs(disp) > DISPLACE_FAIL


def in_rounded_zone(box, side):
    """Is the whole scored side short enough that the rounded-corner trim
    dominates it? (small element -> the side is effectively all corner-zone.)"""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    trim = corner_trim(w, h)
    span = (x1 - x0) if side in ("top", "bottom") else (y1 - y0)
    return (span - 2 * trim) < 2 * MIN_SIDE_LEN  # heavily corner-dominated


def competing_offset(L, box, side, trim):
    """Return the signed offset of the strongest competing line (the audit's
    displacement) and its profile -- thin wrapper used by the bucket rules."""
    return audit_displacement(L, box, side, trim)


def shadow_like(L, box, side, trim, comp_off):
    """Is the band at the competing offset a soft monotone shadow gradient
    rather than a crisp neighbouring edge? Measured as: along the cross-edge
    direction, over the [coord-2, coord+2] window, the luminance profile is
    (weakly) monotone for a large fraction of the side length."""
    H, W = L.shape
    g = _side_geometry(box, side, trim, H, W)
    if g is None:
        return False
    orient, coord, a, b = g
    lo, hi = coord - BAND_HALF, coord + BAND_HALF + 1
    if orient == "h":
        if lo < 0 or hi > H:
            return False
        prof = L[lo:hi, a:b]            # shape (5, len) ; axis0 = cross-edge
    else:
        if lo < 0 or hi > W:
            return False
        prof = L[a:b, lo:hi].T          # -> (5, len)
    if prof.shape[1] == 0:
        return False
    diffs = np.diff(prof, axis=0)       # (4, len)
    # a column is "monotone-ish" if all steps share sign (a smooth ramp)
    same_sign = (np.all(diffs >= -0.5, axis=0) | np.all(diffs <= 0.5, axis=0))
    # AND the crisp single-pixel jump is small relative to the total ramp
    total = np.abs(prof[-1] - prof[0])
    maxstep = np.abs(diffs).max(axis=0)
    soft = maxstep <= 0.75 * np.maximum(total, 1.0)
    frac = float((same_sign & soft).mean())
    return frac >= SHADOW_MONO_FRAC


def box_beyond_ink(L, box, side, trim, cls):
    """For a borderless/text element: is the registered side meaningfully
    beyond the nearest ink, so no strong edge is expected there (padding)?
    Re-measures ink from pixels (contrast vs box modal background)."""
    if cls not in BORDERLESS_PAD_CLASSES:
        return False
    x0, y0, x1, y1 = box
    crop = L[y0:y1, x0:x1]
    if crop.size == 0:
        return False
    bg = float(np.median(crop))
    mask = np.abs(crop - bg) >= TAU_LUM
    if mask.sum() < 3:
        return True  # no ink at all inside a text box -> certainly beyond ink
    ys, xs = np.where(mask)
    iy0, iy1 = int(ys.min()), int(ys.max()) + 1
    ix0, ix1 = int(xs.min()), int(xs.max()) + 1
    w, h = x1 - x0, y1 - y0
    if side == "top":
        gap, half = iy0, h / 2
    elif side == "bottom":
        gap, half = (y1 - y0) - iy1, h / 2
    elif side == "left":
        gap, half = ix0, w / 2
    else:  # right
        gap, half = (x1 - x0) - ix1, w / 2
    return half > 0 and (gap / half) >= PAD_INK_FRAC


def categorize(L, box, side, cls, claimed_other_edges, comp_off):
    """Assign one forensic bucket (a/b/c/e/other) from the RELEASED pixels +
    boxes. Bucket (d) (nuisance) is decided separately (needs a clean
    re-render) and takes precedence right after (a)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    trim = corner_trim(w, h)

    # (a) genuine displacement: no step at the registered coordinate (+/-1px)
    passed, frac, off = at_coordinate_pass(L, box, side, trim)
    if passed is None:
        return "other"
    if not passed:
        return "a_genuine_displacement"

    # (b) thick / multi-line / rounded: the competing edge is consistent with a
    #     stroke >=2px (competing offset is small, 1..2px) OR a rounded zone.
    if in_rounded_zone(box, side):
        return "b_thick_multiline_rounded"
    if comp_off is not None and 1 <= abs(comp_off) <= 2:
        # an at-coord edge AND a near (1-2px) competing edge == a thick/2px
        # stroke or a double rule -- the registered coord is the inner/outer
        # face of the same stroke.
        return "b_thick_multiline_rounded"

    # (c) neighbour / shadow: the registered coordinate carries a confirmed
    #     edge (we are past test (a)); the audit was out-voted by a STRONGER
    #     competing line. By the audit's own +/-LOCALISE_SEARCH window, a
    #     competing line at |offset| >= 3 cannot be the far face of the same
    #     <=2px stroke (that is bucket b's 1-2px regime) -- it is a DISTINCT
    #     neighbouring structure: a sibling/separator/zebra/content edge, the
    #     element's own perpendicular border near a corner, or a soft shadow.
    if comp_off is not None:
        if side in ("top", "bottom"):
            comp_coord = (y0 if side == "top" else y1) + comp_off
        else:
            comp_coord = (x0 if side == "left" else x1) + comp_off
        orient = "h" if side in ("top", "bottom") else "v"
        # (c1) competing line aligns with a DIFFERENT element's claimed edge
        for (eo, ec) in claimed_other_edges:
            if eo == orient and abs(ec - comp_coord) <= NEIGHBOUR_TOL:
                return "c_neighbour_shadow"
        # (c2) soft monotone shadow gradient in the band
        if shadow_like(L, box, side, trim, comp_off):
            return "c_neighbour_shadow"
        # (c3) general distinct-neighbour case: a real edge sits at the
        #      registered coordinate (test a passed) and the stronger competing
        #      line is a SEPARATED line >= 3px away -- a neighbouring structure
        #      (registered content edge, unregistered interior rule, or the
        #      element's own perpendicular side near the corner). This is the
        #      mechanism the reviewer named: the audit's strongest-edge search
        #      is out-voted by a nearby line while the registered coordinate is
        #      itself correctly on an edge.
        if abs(comp_off) >= 3:
            return "c_neighbour_shadow"

    # (e) box-beyond-ink (borderless padding): reached only when an edge IS at
    #     the registered coordinate AND the competing line is within +/-2px (so
    #     not bucket c3); for a padded text box the registered side can still
    #     sit on a faint padding-box edge with the ink edge just inside.
    if box_beyond_ink(L, box, side, trim, cls):
        return "e_box_beyond_ink"

    return "other"


# ------------------------------------------------------------------ per screen
def collect_edges(el):
    """All claimed-side coordinates across the screen, as (orient, coord)
    tuples, for the neighbour-alignment test in bucket (c)."""
    edges = []
    for e in el:
        x0, y0, x1, y1 = e["box"]
        for s in claimed_sides(e):
            if s == "top":
                edges.append(("h", y0))
            elif s == "bottom":
                edges.append(("h", y1))
            elif s == "left":
                edges.append(("v", x0))
            elif s == "right":
                edges.append(("v", x1))
    return edges


def process_screen(L, sc, agg, flagged):
    prov = sc.get("provenance") or {}
    seed = sc["seed"]
    arch = prov.get("archetype", "?")
    nuis = bool(prov.get("capture_nuisance"))
    el = sc["el"]
    all_edges = collect_edges(el)

    for e in el:
        box = e["box"]
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        if w < MIN_SIDE_LEN or h < MIN_SIDE_LEN:
            continue
        cls = e["cls"]
        trim = corner_trim(w, h)
        sides = claimed_sides(e)
        for s in sides:
            # ---- test (1): at-coordinate pass over ALL claimed sides --------
            passed, frac, off = at_coordinate_pass(L, box, s, trim)
            if passed is None:
                continue
            agg["atc_total"] += 1
            if passed:
                agg["atc_pass"] += 1

            # ---- is this side audit-flagged spatial_misalignment? -----------
            if not is_flagged(L, box, s, trim):
                continue
            agg["flagged_total"] += 1
            if passed:
                agg["flagged_atc_pass"] += 1

            comp_off, _prof = competing_offset(L, box, s, trim)
            # other elements' claimed edges (exclude this element's own sides)
            others = [edge for edge in all_edges]
            # remove this element's own four edges so a side doesn't match
            # itself; cheap: filter by coincidence with this element's coords
            own = set()
            own.add(("h", y0)); own.add(("h", y1))
            own.add(("v", x0)); own.add(("v", x1))
            others = [edge for edge in others if edge not in own]

            bucket = categorize(L, box, s, cls, others, comp_off)
            flagged.append(dict(
                seed=seed, cls=cls, archetype=arch, side=s,
                nuisance=int(nuis), box=box, comp_off=comp_off,
                at_coord_pass=int(passed), at_coord_frac=round(frac, 4),
                pre_bucket=bucket))


# ------------------------------------------------------------------ bucket (d)
def resolve_nuisance_bucket(flagged, data, split, agg):
    """Bucket (d): NUISANCE ARTIFACT. For EVERY flagged side on a nuisance
    screen, re-render the CLEAN (nuisance=False) screen and re-run the
    at-coordinate test on the clean pixels. If the side PASSES at-coordinate on
    the clean canvas but FAILS on the released (post-nuisance) pixels, the
    registered coordinate is correctly on the clean painted edge and the failure
    is caused entirely by the capture nuisance (JPEG smear / photometric jitter)
    -- not an annotation error. Such sides become bucket (d).

    PRECEDENCE: (d) is resolved FIRST and takes precedence over (a). A side that
    fails at-coordinate on the released pixels would otherwise be provisionally
    (a) genuine-displacement, but if it passes on the clean canvas it is a
    nuisance artifact, NOT a real displacement -- mislabelling JPEG-smeared
    edges as annotation errors would over-state the genuine-error count (exactly
    the kind of false positive this diagnostic exists to remove). Only sides
    that fail at-coordinate on BOTH the clean and the post-nuisance pixels
    remain (a). Sides on CLEAN screens cannot be (d) and keep their pre_bucket.

    This is the ONLY place the diagnostic imports guidet.synth (a documented
    re-render, allowed for a diagnostic). We re-render once per seed and cache
    the clean luminance map."""
    # consider every flagged side on a nuisance screen (incl. provisional a)
    by_seed = defaultdict(list)
    for r in flagged:
        if r["nuisance"]:
            by_seed[r["seed"]].append(r)
    if not by_seed:
        return

    # lazy import to keep the rest of the script import-independent
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from guidet.synth import gen_screen  # noqa: WPS433 (documented exception)

    gt_dir = os.path.join(data, "gt_v2", split)
    n_seeds = len(by_seed)
    done = 0
    for seed, rows in by_seed.items():
        sc = json.load(open(os.path.join(gt_dir, "%08d.json" % seed)))
        prov = sc["provenance"]
        W, H = sc["width"], sc["height"]
        scale = prov.get("display_scale", sc.get("scale", 1.0))
        try:
            img, _gt, _t = gen_screen(W, H, seed=seed, scale=scale,
                                      nuisance=False)
            Lc = luminance(np.asarray(img.convert("RGB")))
        except Exception as ex:  # pragma: no cover - defensive
            print(f"  [warn] clean re-render failed seed={seed}: {ex}",
                  file=sys.stderr)
            done += 1
            continue
        for r in rows:
            box = r["box"]
            w, h = box[2] - box[0], box[3] - box[1]
            trim = corner_trim(w, h)
            passed_clean, _f, _o = at_coordinate_pass(Lc, box, r["side"], trim)
            # released (post-nuisance) at-coord pass is r["at_coord_pass"]
            if passed_clean and not r["at_coord_pass"]:
                # (d) takes precedence over (a): track how many provisional (a)
                # were rescued as nuisance artifacts.
                if r["pre_bucket"] == "a_genuine_displacement":
                    agg["d_over_a"] = agg.get("d_over_a", 0) + 1
                r["pre_bucket"] = "d_nuisance_artifact"
        done += 1
        if done % 200 == 0:
            print(f"  ... bucket(d) re-render {done}/{n_seeds} seeds",
                  file=sys.stderr)


# ------------------------------------------------------------------ crop export
SIDE_TONE = (255, 64, 64)
BAND_TONE = (64, 160, 255)


def export_crops(flagged, data, split, out_dir, crop_n):
    """Stratified sample of flagged sides -> labelled overlay PNGs + CSV."""
    os.makedirs(out_dir, exist_ok=True)
    # Two-level stratification: first give every BUCKET a fair quota (so the
    # small but important buckets -- (a) genuine displacement, (d) nuisance --
    # are guaranteed representation for the human spot-check), then within each
    # bucket round-robin over (class, archetype, nuisance) strata for spread.
    by_bucket = defaultdict(list)
    for i, r in enumerate(flagged):
        by_bucket[r["pre_bucket"]].append(i)
    present = [b for b in sorted(by_bucket) if by_bucket[b]]
    budget = min(crop_n, len(flagged))
    # base quota per bucket, capped by availability; redistribute leftover
    quota = {}
    remaining = budget
    # first pass: equal share, capped by bucket size
    share = max(1, budget // max(1, len(present)))
    for b in present:
        quota[b] = min(share, len(by_bucket[b]))
        remaining -= quota[b]
    # redistribute any leftover budget to buckets with spare capacity
    changed = True
    while remaining > 0 and changed:
        changed = False
        for b in present:
            if remaining <= 0:
                break
            if quota[b] < len(by_bucket[b]):
                quota[b] += 1
                remaining -= 1
                changed = True

    chosen = []
    for b in present:
        # within-bucket round-robin over (cls, archetype, nuisance)
        sub = defaultdict(list)
        for idx in by_bucket[b]:
            r = flagged[idx]
            sub[(r["cls"], r["archetype"], r["nuisance"])].append(idx)
        subkeys = sorted(sub)
        ptrs = {k: 0 for k in subkeys}
        picked = 0
        while picked < quota[b]:
            progressed = False
            for k in subkeys:
                if picked >= quota[b]:
                    break
                if ptrs[k] < len(sub[k]):
                    chosen.append(sub[k][ptrs[k]])
                    ptrs[k] += 1
                    picked += 1
                    progressed = True
            if not progressed:
                break

    img_dir = os.path.join(data, "images", split)
    img_cache = {}
    csv_rows = []
    for n, idx in enumerate(chosen):
        r = flagged[idx]
        seed = r["seed"]
        if seed not in img_cache:
            img_cache[seed] = Image.open(
                os.path.join(img_dir, "%08d.png" % seed)).convert("RGB")
        im = img_cache[seed]
        x0, y0, x1, y1 = r["box"]
        side = r["side"]
        W, H = im.size
        # crop window around the flagged side
        if side in ("top", "bottom"):
            ey = y0 if side == "top" else y1
            cx0, cy0 = max(0, x0 - 12), max(0, ey - 16)
            cx1, cy1 = min(W, x1 + 12), min(H, ey + 16)
        else:
            ex = x0 if side == "left" else x1
            cx0, cy0 = max(0, ex - 16), max(0, y0 - 12)
            cx1, cy1 = min(W, ex + 16), min(H, y1 + 12)
        scale = 6  # upscale (nearest) so single pixels are visible
        crop = im.crop((cx0, cy0, cx1, cy1)).resize(
            ((cx1 - cx0) * scale, (cy1 - cy0) * scale), Image.NEAREST)
        d = ImageDraw.Draw(crop)

        def sx(x):
            return int((x - cx0) * scale)

        def sy(y):
            return int((y - cy0) * scale)

        # draw the registered side (red) and the +/-2px band (blue dashed-ish)
        if side in ("top", "bottom"):
            ey = y0 if side == "top" else y1
            d.line([(sx(x0), sy(ey)), (sx(x1), sy(ey))], fill=SIDE_TONE, width=2)
            d.line([(sx(x0), sy(ey - BAND_HALF)), (sx(x1), sy(ey - BAND_HALF))],
                   fill=BAND_TONE, width=1)
            d.line([(sx(x0), sy(ey + BAND_HALF)), (sx(x1), sy(ey + BAND_HALF))],
                   fill=BAND_TONE, width=1)
        else:
            ex = x0 if side == "left" else x1
            d.line([(sx(ex), sy(y0)), (sx(ex), sy(y1))], fill=SIDE_TONE, width=2)
            d.line([(sx(ex - BAND_HALF), sy(y0)), (sx(ex - BAND_HALF), sy(y1))],
                   fill=BAND_TONE, width=1)
            d.line([(sx(ex + BAND_HALF), sy(y0)), (sx(ex + BAND_HALF), sy(y1))],
                   fill=BAND_TONE, width=1)

        fname = (f"{n:03d}_{r['pre_bucket']}_{r['cls']}_{r['archetype']}"
                 f"_{seed}_{side}.png")
        crop.save(os.path.join(out_dir, fname))
        csv_rows.append(dict(
            file=fname, seed=seed, cls=r["cls"], archetype=r["archetype"],
            side=side, nuisance=r["nuisance"], auto_bucket=r["pre_bucket"],
            human_verdict="", notes=""))

    csv_path = os.path.join(out_dir, "adjudication.csv")
    with open(csv_path, "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=[
            "file", "seed", "cls", "archetype", "side", "nuisance",
            "auto_bucket", "human_verdict", "notes"])
        wri.writeheader()
        wri.writerows(csv_rows)
    return len(csv_rows), csv_path


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/dataset100k")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most this many sidecars (0 = all)")
    ap.add_argument("--crop-n", type=int, default=280,
                    help="number of stratified flagged crops to export")
    ap.add_argument("--out", default="out/audit")
    ap.add_argument("--sample-dir", default="audit_misalignment_sample")
    args = ap.parse_args()

    gt_dir = os.path.join(args.data, "gt_v2", args.split)
    img_dir = os.path.join(args.data, "images", args.split)
    if not os.path.isdir(gt_dir):
        sys.exit(f"no gt_v2 dir: {gt_dir}")
    files = sorted(f for f in os.listdir(gt_dir) if f.endswith(".json"))
    if args.limit:
        files = files[:args.limit]
    os.makedirs(args.out, exist_ok=True)

    agg = dict(atc_total=0, atc_pass=0, flagged_total=0, flagged_atc_pass=0)
    flagged = []
    n_done = 0
    n_missing = 0
    for fn in files:
        sc = json.load(open(os.path.join(gt_dir, fn)))
        img_path = os.path.join(img_dir, "%08d.png" % sc["seed"])
        if not os.path.exists(img_path):
            n_missing += 1
            continue
        L = luminance(np.asarray(Image.open(img_path).convert("RGB")))
        process_screen(L, sc, agg, flagged)
        n_done += 1
        if n_done % 250 == 0:
            print(f"  ... {n_done}/{len(files)} screens"
                  f"  (flagged so far: {agg['flagged_total']})", file=sys.stderr)

    # bucket (d): nuisance resolution (re-render clean) ----------------------
    print(f"resolving bucket (d) over nuisance screens "
          f"(flagged={agg['flagged_total']}) ...", file=sys.stderr)
    resolve_nuisance_bucket(flagged, args.data, args.split, agg)

    # ----------------------------------------------------------- bucket tally
    PRECEDENCE = [
        "a_genuine_displacement",
        "d_nuisance_artifact",
        "b_thick_multiline_rounded",
        "c_neighbour_shadow",
        "e_box_beyond_ink",
        "other",
    ]
    counts = Counter(r["pre_bucket"] for r in flagged)
    bucket_table = {b: counts.get(b, 0) for b in PRECEDENCE}
    n_flag = agg["flagged_total"]

    atc_rate = agg["atc_pass"] / agg["atc_total"] if agg["atc_total"] else None
    flagged_atc_rate = (agg["flagged_atc_pass"] / agg["flagged_total"]
                        if agg["flagged_total"] else None)

    summary = {
        "config": {
            "data": args.data, "split": args.split,
            "n_screens": n_done, "n_missing_images": n_missing,
            "BAND_HALF": BAND_HALF, "TAU_LUM": TAU_LUM, "PASS_FRAC": PASS_FRAC,
            "CORNER_TRIM": CORNER_TRIM, "ROUND_FRAC": ROUND_FRAC,
            "ROUND_CAP": ROUND_CAP, "MIN_SIDE_LEN": MIN_SIDE_LEN,
            "LOCALISE_SEARCH": LOCALISE_SEARCH, "DISPLACE_FAIL": DISPLACE_FAIL,
            "AT_COORD_HALF": AT_COORD_HALF, "NEIGHBOUR_TOL": NEIGHBOUR_TOL,
            "luminance": "0.299R+0.587G+0.114B",
            "measured_on": "released post-nuisance PNGs (bucket d also re-renders clean)",
            "precedence": "a -> d -> b -> c -> e -> other",
        },
        "test1_at_coordinate_pass_rate": {
            "all_claimed_sides": {
                "pass": agg["atc_pass"], "tot": agg["atc_total"],
                "rate": atc_rate,
                "note": "luminance step >= TAU across the registered edge line "
                        "(+/-1px), over >= 50% of the corner-trimmed side; NOT "
                        "a +/-2px strongest-edge search.",
            },
            "within_flagged_spatial_misalignment": {
                "pass": agg["flagged_atc_pass"], "tot": agg["flagged_total"],
                "rate": flagged_atc_rate,
                "note": "of the audit's spatial_misalignment-flagged sides, the "
                        "fraction that DO have an edge at the registered "
                        "coordinate (i.e. are NOT genuine displacement).",
            },
        },
        "test2_forensic_buckets": {
            "n_flagged_sides": n_flag,
            "buckets": {
                b: {"count": bucket_table[b],
                    "pct_of_flagged": (bucket_table[b] / n_flag) if n_flag else None,
                    "pct_of_all_claimed_sides": (bucket_table[b] / agg["atc_total"])
                    if agg["atc_total"] else None}
                for b in PRECEDENCE
            },
            "genuine_displacement_a": {
                "count": bucket_table["a_genuine_displacement"],
                "pct_of_flagged": (bucket_table["a_genuine_displacement"] / n_flag)
                if n_flag else None,
                "pct_of_all_claimed_sides":
                    (bucket_table["a_genuine_displacement"] / agg["atc_total"])
                    if agg["atc_total"] else None,
                "note": "the ONLY bucket that is a real annotation error.",
            },
            "d_over_a_reclassified": {
                "count": agg.get("d_over_a", 0),
                "note": "flagged sides that fail at-coordinate on the released "
                        "(post-nuisance) pixels but PASS on the clean re-render: "
                        "would be (a) but are nuisance artifacts (d) -- (d) "
                        "precedes (a). These would over-state genuine errors if "
                        "counted as (a).",
            },
        },
        "labels": {
            "a_genuine_displacement": "no edge at registered coord (real error)",
            "b_thick_multiline_rounded": "edge at coord; stronger one within +/-2px (>=2px stroke / rounded zone)",
            "c_neighbour_shadow": "edge at coord; stronger competing edge is a neighbour box edge or soft shadow",
            "d_nuisance_artifact": "passes at-coord on clean re-render, fails on post-nuisance pixels",
            "e_box_beyond_ink": "borderless box padded past the ink (no strong edge expected)",
            "other": "edge at coord; competing edge unattributed",
        },
    }

    json_path = os.path.join(args.out, "misalignment_diag_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # full flagged-rows CSV (for reproducibility / re-bucketing)
    flag_csv = os.path.join(args.out, "misalignment_flagged_sides.csv")
    with open(flag_csv, "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=[
            "seed", "cls", "archetype", "side", "nuisance", "comp_off",
            "at_coord_pass", "at_coord_frac", "pre_bucket", "box"])
        wri.writeheader()
        for r in flagged:
            rr = dict(r)
            rr["box"] = json.dumps(rr["box"])
            wri.writerow({k: rr[k] for k in [
                "seed", "cls", "archetype", "side", "nuisance", "comp_off",
                "at_coord_pass", "at_coord_frac", "pre_bucket", "box"]})

    # stratified crops + adjudication CSV
    print("exporting stratified crops ...", file=sys.stderr)
    n_crops, adj_csv = export_crops(flagged, args.data, args.split,
                                    args.sample_dir, args.crop_n)

    # ----------------------------------------------------------- console report
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.4f}%"

    print()
    print(f"screens processed         : {n_done}  (missing images {n_missing})")
    print(f"claimed sides scored      : {agg['atc_total']}")
    print(f"audit-flagged spatial_mis : {n_flag}  "
          f"({pct(n_flag / agg['atc_total'] if agg['atc_total'] else None)} "
          f"of claimed sides)")
    print()
    print("=== TEST 1: edge-at-registered-coordinate pass rate ===")
    print(f"  over ALL claimed sides   : {agg['atc_pass']}/{agg['atc_total']} "
          f"= {pct(atc_rate)}")
    print(f"  within FLAGGED subset    : {agg['flagged_atc_pass']}/{n_flag} "
          f"= {pct(flagged_atc_rate)}")
    print()
    print("=== TEST 2: forensic bucket breakdown of the flagged subset ===")
    for b in PRECEDENCE:
        c = bucket_table[b]
        print(f"  {b:28} {c:7d}  {pct(c / n_flag if n_flag else None):>10} "
              f"of flagged   "
              f"{pct(c / agg['atc_total'] if agg['atc_total'] else None):>10} "
              f"of all claimed sides")
    a = bucket_table["a_genuine_displacement"]
    print()
    print(f"  >>> GENUINE DISPLACEMENT (a): {a}  "
          f"= {pct(a / n_flag if n_flag else None)} of flagged, "
          f"{pct(a / agg['atc_total'] if agg['atc_total'] else None)} of "
          f"ALL claimed sides")
    print()
    print(f"wrote {json_path}")
    print(f"wrote {flag_csv}")
    print(f"wrote {n_crops} crops + {adj_csv}")


if __name__ == "__main__":
    main()
