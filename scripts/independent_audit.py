"""Independent, pixel-level audit of the tinydet GT sidecars.

This script is a *deliberately independent* re-measurement of the released
ground truth. It is the external check on the generator: to be able to catch a
shared-implementation defect in the generator's own paint-time
visibility/registration logic, this script **must not import any of that
logic**. It imports nothing from ``guidet.synth`` (no ``visible``, no ``vis``,
no ``GT``, no ``gen_screen``). It reads, from disk only:

  1. the rendered PNG  (``out/dataset100k/images/<split>/<seed>.png``)
  2. the released v2 GT sidecar (``out/dataset100k/gt_v2/<split>/<seed>.json``)

and re-measures every property below with its own numpy/PIL code on the image
luminance ``L = 0.299 R + 0.587 G + 0.114 B``.

The PNGs are the *released* pixels: capture nuisances (JPEG round-trips,
photometric jitter) have already been baked in before the GT was frozen, so
every measurement here is taken on the post-nuisance image a reuser actually
sees. This is intentionally a harder, more honest test than measuring on the
clean pre-nuisance canvas.

Checks
------
1. **Boundary visibility, per side, length-weighted** (the headline). For each
   element claiming a border -- ``border=true`` claims all four sides,
   ``sides=[t,r,b,l]`` claims only the ``true`` sides -- walk the claimed side
   pixel by pixel. At each pixel, look in a thin band of half-width
   ``BAND_HALF`` (=2 px) on each side of the edge and take the max
   ``|L_inside - L_outside|`` over the band. The side *passes* if the fraction
   of its (corner-trimmed) length at which that step reaches ``TAU_LUM`` (=8.0
   on the 0..255 scale) is at least ``PASS_FRAC`` (=0.5). This is a
   **length-weighted** statistic: at least half the side must show a visible
   step. (The generator's own test takes a *per-channel max* difference and
   samples only the middle third of one side; this audit is on **luminance**,
   over **(almost) the full side length**, per side -- a slightly different and
   independent statistic, by design.) Corner regions are trimmed
   (``CORNER_TRIM`` plus a size-scaled rounded-corner zone) so anti-aliased
   round corners cannot manufacture false failures.

2. **Box-vs-pixel geometry agreement** for bordered elements: the strongest
   luminance step near each claimed side should sit on the claimed coordinate.
   For each claimed side we search +/-``LOCALISE_SEARCH`` px for the row/column
   of peak mean-|step| and record the signed displacement. The per-element
   localisation error is the max |displacement| over its claimed sides.

3. **Borderless extent vs ink** for borderless text/icon elements
   (``border=false, sides=null, cls in {label, icon}``): the box should tightly
   bound the ink. The released ``content`` ink boxes are byte-identical to these
   element boxes (the box is *born* from the ink), so comparing the box to a
   content box is circular -- it would always report IoU 1.0 and prove nothing.
   Instead we **re-measure the ink extent from the pixels**: inside the box we
   threshold luminance contrast vs the box's modal (median) background at
   ``TAU_LUM`` and take the tight bbox of the contrasting pixels, then report
   IoU(released box, pixel-measured ink bbox). Gross mismatches (low IoU) are
   flagged. The content-box agreement is reported separately as an internal
   consistency figure, clearly labelled as non-independent.

4. **Spurious / missed (best-effort, approximate).** *Spurious:* a registered
   box whose interior is essentially flat (luminance std below ``FLAT_STD`` and
   peak-to-peak below ``FLAT_PTP``) -- a box over empty pixels with no ink and no
   internal boundary. *Missed:* a coarse lower-bound count of large
   high-contrast connected ink regions not covered by any registered box. This
   is inherently approximate against a dense GT and is reported as an indicator
   only, never as a precise miss rate.

Outputs
-------
* ``out/audit/independent_audit.csv``         -- one row per flagged element.
* ``out/audit/independent_audit_summary.json``-- aggregate + stratified rates.
* ``out/audit/audit_table.tex``               -- compact booktabs LaTeX table.

Run
---
    python scripts/independent_audit.py                  # all sidecars in val
    python scripts/independent_audit.py --limit 500      # quick subset
    python scripts/independent_audit.py --split val --data out/dataset100k
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

# ------------------------------------------------------------------ thresholds
BAND_HALF = 2          # px each side of the edge for the step measurement
TAU_LUM = 8.0          # luminance step (0..255) that counts as "a visible step"
TAU_CHROMA = 8.0       # per-channel step (0..255) for the independent chroma check
PASS_FRAC = 0.5        # >= this fraction of side length must show the step
CORNER_TRIM = 2        # px trimmed at each end of a side (AA / true corner)
ROUND_FRAC = 0.18      # extra corner-zone trim = ROUND_FRAC*min(w,h), capped
ROUND_CAP = 12         # px cap on the rounded-corner trim
MIN_SIDE_LEN = 8       # px: sides shorter than this (after trim) are not scored
LOCALISE_SEARCH = 4    # px search radius for edge-localisation error
BORDERLESS_IOU_FAIL = 0.5   # IoU(box, tight ink bbox) below this == loose box
FLAT_STD = 3.0         # interior luminance std below this == "flat"
FLAT_PTP = 12.0        # interior luminance peak-to-peak below this == "flat"

INK_CLASSES = {"label", "icon"}   # borderless extent check applies to these

# error categories
CAT_INVISIBLE = "invisible_side"
CAT_DISPLACED = "displaced_edge"
CAT_LOOSE = "loose_borderless_box"
CAT_SPURIOUS = "flat_spurious_box"

# The four manuscript-facing failure categories (Task 3 category split). A
# claimed side that fails the luminance visibility test is split by an
# independent per-channel chroma re-measurement:
#   (i)  confirmed_invisible        -- fails luminance AND fails per-channel chroma
#                                      (a real label-noise case: the "boundary
#                                       label-noise floor" the manuscript reserves
#                                       this term for)
#   (ii) spatial_misalignment       -- the edge is present but localised beyond the
#                                      +/-DISPLACE_FAIL px band (== CAT_DISPLACED)
#   (iii) audit_false_negative_chroma -- fails luminance but PASSES per-channel
#                                      chroma (chromatically visible, low luminance
#                                      contrast; NOT a real annotation error -- it
#                                      is an artefact of the luminance-only test)
#   (iv) borderless_extent_failure  -- loose borderless ink box (== CAT_LOOSE)
FCAT_CONFIRMED_INVISIBLE = "confirmed_invisible"
FCAT_SPATIAL_MISALIGNMENT = "spatial_misalignment"
FCAT_AUDIT_FN_CHROMA = "audit_false_negative_chroma"
FCAT_BORDERLESS_EXTENT = "borderless_extent_failure"

DISPLACE_FAIL = 2      # px: edge-localisation error above this == displaced


def luminance(rgb: np.ndarray) -> np.ndarray:
    """L = 0.299R + 0.587G + 0.114B as float32, shape (H, W)."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    return 0.299 * r + 0.587 * g + 0.114 * b


def corner_trim(w: int, h: int) -> int:
    """End-trim per side: a fixed AA margin plus a size-scaled rounded-corner
    zone (independent of the generator's actual radius -- a conservative upper
    bound on the corner radius, so AA round corners never count against a
    side)."""
    return CORNER_TRIM + min(ROUND_CAP, int(ROUND_FRAC * min(w, h)))


def side_visibility(L: np.ndarray, box, side: str, trim: int):
    """Length-weighted visibility of one claimed side.

    Returns (pass_fraction, scored_length) or (None, 0) if the side cannot be
    measured (off-image band, or too short after trimming)."""
    x0, y0, x1, y1 = box
    H, W = L.shape

    if side in ("top", "bottom"):
        ey = y0 if side == "top" else y1            # edge row (exclusive y1)
        # band straddling the edge: [ey-BAND_HALF, ey+BAND_HALF)
        if ey - BAND_HALF < 0 or ey + BAND_HALF > H:
            return None, 0
        xa, xb = x0 + trim, x1 - trim
        if xb - xa < MIN_SIDE_LEN:
            return None, 0
        inside_off = -1 if side == "bottom" else 0   # row just inside the box
        # For each column, max |L_in - L_out| over the band rows.
        out = L[ey - BAND_HALF:ey, xa:xb]            # rows strictly outside
        inn = L[ey:ey + BAND_HALF, xa:xb]            # rows strictly inside
        # max over band x max over band (broadcast): take each side's extreme
        steps = np.abs(inn.max(0) - out.min(0))
        steps = np.maximum(steps, np.abs(out.max(0) - inn.min(0)))
    else:  # left / right (vertical edges)
        ex = x0 if side == "left" else x1
        if ex - BAND_HALF < 0 or ex + BAND_HALF > W:
            return None, 0
        ya, yb = y0 + trim, y1 - trim
        if yb - ya < MIN_SIDE_LEN:
            return None, 0
        out = L[ya:yb, ex - BAND_HALF:ex]            # cols strictly outside
        inn = L[ya:yb, ex:ex + BAND_HALF]            # cols strictly inside
        steps = np.abs(inn.max(1) - out.min(1))
        steps = np.maximum(steps, np.abs(out.max(1) - inn.min(1)))

    n = steps.size
    if n == 0:
        return None, 0
    frac = float((steps >= TAU_LUM).mean())
    return frac, n


def side_chroma_visibility(rgb: np.ndarray, box, side: str, trim: int):
    """Independent per-CHANNEL chroma visibility of one claimed side.

    Mirrors ``side_visibility`` exactly -- same +/-BAND_HALF band, same
    corner-trimmed length, same PASS_FRAC length-weighting -- but the per-pixel
    step is the **max over the R, G, B channels** of |inside-outside| instead of
    the luminance step. This catches sides that are chromatically visible (a
    coloured edge between two surfaces of near-equal luminance) which the
    luminance-only test misses. Returns (pass_fraction, scored_length) or
    (None, 0) if unmeasurable, with the same geometry guards as the luminance
    test."""
    x0, y0, x1, y1 = box
    H, W = rgb.shape[:2]
    rgbf = rgb.astype(np.float32)

    if side in ("top", "bottom"):
        ey = y0 if side == "top" else y1
        if ey - BAND_HALF < 0 or ey + BAND_HALF > H:
            return None, 0
        xa, xb = x0 + trim, x1 - trim
        if xb - xa < MIN_SIDE_LEN:
            return None, 0
        out = rgbf[ey - BAND_HALF:ey, xa:xb, :]        # rows strictly outside
        inn = rgbf[ey:ey + BAND_HALF, xa:xb, :]        # rows strictly inside
        # per channel, per column: extreme |in-out| over the band rows
        steps_c = np.abs(inn.max(0) - out.min(0))
        steps_c = np.maximum(steps_c, np.abs(out.max(0) - inn.min(0)))
        # max over channels -> one statistic per column
        steps = steps_c.max(-1)
    else:  # left / right (vertical edges)
        ex = x0 if side == "left" else x1
        if ex - BAND_HALF < 0 or ex + BAND_HALF > W:
            return None, 0
        ya, yb = y0 + trim, y1 - trim
        if yb - ya < MIN_SIDE_LEN:
            return None, 0
        out = rgbf[ya:yb, ex - BAND_HALF:ex, :]        # cols strictly outside
        inn = rgbf[ya:yb, ex:ex + BAND_HALF, :]        # cols strictly inside
        steps_c = np.abs(inn.max(1) - out.min(1))
        steps_c = np.maximum(steps_c, np.abs(out.max(1) - inn.min(1)))
        steps = steps_c.max(-1)

    n = steps.size
    if n == 0:
        return None, 0
    frac = float((steps >= TAU_CHROMA).mean())
    return frac, n


def edge_localisation(L: np.ndarray, box, side: str, trim: int):
    """Signed displacement (px) of the strongest luminance step near a claimed
    side from the claimed coordinate. Searches +/-LOCALISE_SEARCH. Positive =
    the strongest step sits outside the claimed edge. None if unmeasurable."""
    x0, y0, x1, y1 = box
    H, W = L.shape
    if side in ("top", "bottom"):
        ey = y0 if side == "top" else y1
        xa, xb = x0 + trim, x1 - trim
        if xb - xa < MIN_SIDE_LEN:
            return None
        best, best_d = -1.0, None
        for d in range(-LOCALISE_SEARCH, LOCALISE_SEARCH + 1):
            r = ey + d
            if r - 1 < 0 or r + 1 > H:
                continue
            step = float(np.abs(L[r, xa:xb] - L[r - 1, xa:xb]).mean())
            if step > best:
                best, best_d = step, d
        return best_d
    else:
        ex = x0 if side == "left" else x1
        ya, yb = y0 + trim, y1 - trim
        if yb - ya < MIN_SIDE_LEN:
            return None
        best, best_d = -1.0, None
        for d in range(-LOCALISE_SEARCH, LOCALISE_SEARCH + 1):
            c = ex + d
            if c - 1 < 0 or c + 1 > W:
                continue
            step = float(np.abs(L[ya:yb, c] - L[ya:yb, c - 1]).mean())
            if step > best:
                best, best_d = step, d
        return best_d


def claimed_sides(e) -> list:
    if e.get("border"):
        return ["top", "right", "bottom", "left"]
    s = e.get("sides")
    if s:
        names = ("top", "right", "bottom", "left")
        return [nm for nm, on in zip(names, s) if on]
    return []


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


def ink_bbox_threshold(L, box):
    """Fallback tight ink bbox from luminance contrast vs the box's modal
    background (median). Returns None if no salient ink found."""
    x0, y0, x1, y1 = box
    crop = L[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    bg = float(np.median(crop))
    mask = np.abs(crop - bg) >= TAU_LUM
    if mask.sum() < 3:
        return None
    ys, xs = np.where(mask)
    return [x0 + int(xs.min()), y0 + int(ys.min()),
            x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1]


def interior_flat(L, box):
    """Is the box interior essentially flat (no ink, no internal boundary)?
    Measured on an inset interior so the box's own boundary doesn't count."""
    x0, y0, x1, y1 = box
    inset = 2
    ix0, iy0 = x0 + inset, y0 + inset
    ix1, iy1 = x1 - inset, y1 - inset
    if ix1 - ix0 < 4 or iy1 - iy0 < 4:
        return False  # too small to judge
    crop = L[iy0:iy1, ix0:ix1]
    if crop.size == 0:
        return False
    return float(crop.std()) < FLAT_STD and float(np.ptp(crop)) < FLAT_PTP


def depth_of(eid, parent_map, _cache):
    """Containment depth via the parent chain (0 = root). Cycle-guarded."""
    if eid in _cache:
        return _cache[eid]
    d, cur, seen = 0, eid, set()
    while True:
        p = parent_map.get(cur)
        if p is None or p in seen:
            break
        seen.add(cur)
        cur = p
        d += 1
        if d > 64:
            break
    _cache[eid] = d
    return d


def audit_screen(L, rgb, sc, rows, agg):
    """Audit one screen. Appends flagged-element rows to `rows`, updates the
    aggregate counters in `agg`."""
    prov = sc.get("provenance") or {}
    seed = sc["seed"]
    arch = prov.get("archetype", "?")
    tone = prov.get("theme_tone", "?")
    scale = prov.get("display_scale", sc.get("scale", "?"))
    nuis = "nuisance" if prov.get("capture_nuisance") else "clean"
    era = prov.get("era", "?")
    ws = prov.get("writing_system", "?")

    el = sc["el"]
    content_set = set(tuple(c) for c in sc.get("content", []))
    parent_map = {e["id"]: e.get("parent") for e in el}
    depth_cache = {}

    strata = dict(archetype=arch, scale=scale, theme=tone,
                  nuisance=nuis, era=era, writing_system=ws)

    def bump(key, sub, passed):
        agg[key][sub]["tot"] += 1
        if passed:
            agg[key][sub]["pass"] += 1

    for e in el:
        box = e["box"]
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        cls = e["cls"]
        role = e.get("source_role", cls)
        depth = depth_of(e["id"], parent_map, depth_cache)
        btype = ("full" if e.get("border")
                 else ("partial" if e.get("sides") else "borderless"))

        # ---- Check 1 + 2: claimed boundaries -----------------------------
        sides = claimed_sides(e)
        if sides and w >= MIN_SIDE_LEN and h >= MIN_SIDE_LEN:
            trim = corner_trim(w, h)
            any_invisible = False         # any side fails the luminance test
            any_confirmed = False         # any side fails luminance AND chroma
            worst_frac = 1.0
            max_disp = 0
            measured_any = False
            for s in sides:
                frac, n = side_visibility(L, box, s, trim)
                if frac is None:
                    continue
                measured_any = True
                # per-side luminance visibility tally (length-weighted)
                agg["side_total"][0] += 1
                side_lum_pass = frac >= PASS_FRAC
                if side_lum_pass:
                    agg["side_pass"][0] += 1

                # ---- category split (Task 3) -----------------------------
                # Every measured side gets exactly one primary category:
                #   lum-pass + not displaced  -> visible (audit pass)
                #   lum-pass + displaced      -> spatial_misalignment
                #   lum-fail + chroma-pass    -> audit_false_negative_chroma
                #   lum-fail + chroma-fail    -> confirmed_invisible
                disp = edge_localisation(L, box, s, trim)
                side_disp = abs(disp) if disp is not None else 0
                max_disp = max(max_disp, side_disp)

                if side_lum_pass:
                    if side_disp > DISPLACE_FAIL:
                        agg["side_cat"][FCAT_SPATIAL_MISALIGNMENT] += 1
                        rows.append(dict(seed=seed, cls=cls, source_role=role,
                                         boundary_type=btype, archetype=arch,
                                         scale=scale, theme=tone, nuisance=nuis,
                                         depth=depth, side=s,
                                         category=FCAT_SPATIAL_MISALIGNMENT,
                                         measured_value=int(side_disp),
                                         box=box))
                    else:
                        agg["side_cat"]["visible"] += 1
                else:
                    any_invisible = True
                    worst_frac = min(worst_frac, frac)
                    cfrac, cn = side_chroma_visibility(rgb, box, s, trim)
                    chroma_pass = (cfrac is not None) and (cfrac >= PASS_FRAC)
                    if chroma_pass:
                        agg["side_cat"][FCAT_AUDIT_FN_CHROMA] += 1
                        rows.append(dict(seed=seed, cls=cls, source_role=role,
                                         boundary_type=btype, archetype=arch,
                                         scale=scale, theme=tone, nuisance=nuis,
                                         depth=depth, side=s,
                                         category=FCAT_AUDIT_FN_CHROMA,
                                         measured_value=round(
                                             cfrac if cfrac is not None else 0.0,
                                             4),
                                         box=box))
                    else:
                        any_confirmed = True
                        agg["side_cat"][FCAT_CONFIRMED_INVISIBLE] += 1
                        rows.append(dict(seed=seed, cls=cls, source_role=role,
                                         boundary_type=btype, archetype=arch,
                                         scale=scale, theme=tone, nuisance=nuis,
                                         depth=depth, side=s,
                                         category=FCAT_CONFIRMED_INVISIBLE,
                                         measured_value=round(worst_frac, 4),
                                         box=box))

            if measured_any:
                # element-level luminance visibility (all claimed sides pass the
                # luminance test) -- unchanged headline statistic.
                vis_passed = not any_invisible
                # element-level CONFIRMED visibility: no side is confirmed
                # invisible (chroma-rescued sides do not fail the element).
                conf_passed = not any_confirmed
                bump("overall", "_all", vis_passed)
                for sk, sv in strata.items():
                    bump(sk, sv, vis_passed)
                agg["by_btype"][btype]["tot"] += 1
                agg["by_btype"][btype]["pass"] += int(vis_passed)
                agg["by_cls"][cls]["tot"] += 1
                agg["by_cls"][cls]["pass"] += int(vis_passed)
                agg["by_depth"][min(depth, 4)]["tot"] += 1
                agg["by_depth"][min(depth, 4)]["pass"] += int(vis_passed)
                # element-level CONFIRMED-invisible tally (label-noise floor)
                agg["el_conf_total"][0] += 1
                if conf_passed:
                    agg["el_conf_pass"][0] += 1

                # displacement total (one per measured element)
                if vis_passed and max_disp > DISPLACE_FAIL:
                    agg["disp_fail"][0] += 1
                agg["disp_total"][0] += 1
                agg["disp_hist"][int(min(max_disp, LOCALISE_SEARCH))] += 1

        # ---- Check 3: borderless extent vs ink ---------------------------
        # Independent path: re-measure ink from the PIXELS (a content-box
        # comparison is circular -- the box IS the released content box).
        if (not e.get("border") and not e.get("sides")
                and cls in INK_CLASSES and w >= 4 and h >= 4):
            # internal-consistency note (non-independent): is the box also a
            # released content ink box? (tracked separately, not the headline)
            if tuple(box) in content_set:
                agg["borderless_content_match"][0] += 1
            agg["borderless_content_total"][0] += 1

            ib = ink_bbox_threshold(L, box)   # PIXEL re-measurement
            if ib is None:
                # no contrasting ink found inside a borderless ink box ->
                # an empty/flat ink region: count as a borderless-extent failure
                agg["borderless_total"][0] += 1
                rows.append(dict(seed=seed, cls=cls, source_role=role,
                                 boundary_type=btype, archetype=arch,
                                 scale=scale, theme=tone, nuisance=nuis,
                                 depth=depth, side="",
                                 category=FCAT_BORDERLESS_EXTENT,
                                 measured_value=0.0, box=box))
            else:
                jv = iou(box, ib)
                agg["borderless_total"][0] += 1
                loose = jv < BORDERLESS_IOU_FAIL
                if not loose:
                    agg["borderless_pass"][0] += 1
                agg["iou_sum"][0] += jv
                if loose:
                    rows.append(dict(seed=seed, cls=cls, source_role=role,
                                     boundary_type=btype, archetype=arch,
                                     scale=scale, theme=tone, nuisance=nuis,
                                     depth=depth, side="",
                                     category=FCAT_BORDERLESS_EXTENT,
                                     measured_value=round(jv, 4), box=box))

        # ---- Check 4 (spurious): flat registered box ---------------------
        # Apply to boxes large enough to judge and not tiny ink atoms.
        if w >= 12 and h >= 12 and interior_flat(L, box):
            # a flat box with NO claimed boundary visible is the strong case;
            # if it claims a border we only flag when the boundary also failed
            has_bound = bool(sides)
            if not has_bound:
                agg["spurious_n"][0] += 1
                rows.append(dict(seed=seed, cls=cls, source_role=role,
                                 boundary_type=btype, archetype=arch,
                                 scale=scale, theme=tone, nuisance=nuis,
                                 depth=depth, side="", category=CAT_SPURIOUS,
                                 measured_value=0.0, box=box))
        agg["el_total"][0] += 1


def new_agg():
    def d():
        return defaultdict(lambda: {"tot": 0, "pass": 0})
    return {
        "overall": d(), "archetype": d(), "scale": d(), "theme": d(),
        "nuisance": d(), "era": d(), "writing_system": d(),
        "by_btype": d(), "by_cls": d(), "by_depth": d(),
        "side_total": [0], "side_pass": [0],
        # per-side category split (Task 3): visible / spatial_misalignment /
        # audit_false_negative_chroma / confirmed_invisible
        "side_cat": Counter(),
        # element-level CONFIRMED-invisible (no side fails luminance AND chroma)
        "el_conf_total": [0], "el_conf_pass": [0],
        "disp_total": [0], "disp_fail": [0], "disp_hist": Counter(),
        "borderless_total": [0], "borderless_pass": [0], "iou_sum": [0.0],
        "borderless_content_match": [0], "borderless_content_total": [0],
        "spurious_n": [0], "el_total": [0],
        "screens": [0],
    }


def rate(d):
    return (d["pass"] / d["tot"]) if d["tot"] else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/dataset100k")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0,
                    help="audit at most this many sidecars (0 = all)")
    ap.add_argument("--out", default="out/audit")
    args = ap.parse_args()

    gt_dir = os.path.join(args.data, "gt_v2", args.split)
    img_dir = os.path.join(args.data, "images", args.split)
    if not os.path.isdir(gt_dir):
        sys.exit(f"no gt_v2 dir: {gt_dir}")
    files = sorted(f for f in os.listdir(gt_dir) if f.endswith(".json"))
    if args.limit:
        files = files[:args.limit]
    os.makedirs(args.out, exist_ok=True)

    agg = new_agg()
    rows = []
    n_done = 0
    n_missing_img = 0
    for fn in files:
        sc = json.load(open(os.path.join(gt_dir, fn)))
        img_path = os.path.join(img_dir, "%08d.png" % sc["seed"])
        if not os.path.exists(img_path):
            n_missing_img += 1
            continue
        rgb = np.asarray(Image.open(img_path).convert("RGB"))
        L = luminance(rgb)
        audit_screen(L, rgb, sc, rows, agg)
        agg["screens"][0] += 1
        n_done += 1
        if n_done % 250 == 0:
            print(f"  ... {n_done}/{len(files)} screens", file=sys.stderr)

    # ----------------------------------------------------------- write CSV
    csv_path = os.path.join(args.out, "independent_audit.csv")
    cols = ["seed", "cls", "source_role", "boundary_type", "archetype",
            "scale", "theme", "nuisance", "depth", "side", "category",
            "measured_value", "box"]
    with open(csv_path, "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=cols)
        wri.writeheader()
        for r in rows:
            r = dict(r)
            r["box"] = json.dumps(r["box"])
            wri.writerow(r)

    # ------------------------------------------------------ summary numbers
    cat_counts = Counter(r["category"] for r in rows)
    side_tot = agg["side_total"][0]
    side_pass = agg["side_pass"][0]
    el_vis_tot = agg["overall"]["_all"]["tot"]
    el_vis_pass = agg["overall"]["_all"]["pass"]
    borderless_tot = agg["borderless_total"][0]

    # ---- categorized failure breakdown (Task 3) --------------------------
    # Per-side partition: every measured claimed side falls in exactly ONE of
    # {visible, spatial_misalignment, audit_false_negative_chroma,
    #  confirmed_invisible}; their counts sum to side_tot.
    sc_cat = agg["side_cat"]
    n_visible = sc_cat["visible"]
    n_spatial = sc_cat[FCAT_SPATIAL_MISALIGNMENT]
    n_fn_chroma = sc_cat[FCAT_AUDIT_FN_CHROMA]
    n_confirmed = sc_cat[FCAT_CONFIRMED_INVISIBLE]
    n_borderless_fail = borderless_tot - agg["borderless_pass"][0]

    def _r(num, den):
        return (num / den) if den else None

    # Audit PASS = side is not a real annotation error. A chroma-rescued side
    # (audit_false_negative_chroma) is chromatically visible -> NOT a real
    # error -> counted as a pass. confirmed_invisible and spatial_misalignment
    # are the real-failure side categories.
    n_side_audit_pass = n_visible + n_fn_chroma
    n_side_real_fail = n_confirmed + n_spatial
    el_conf_tot = agg["el_conf_total"][0]
    el_conf_pass = agg["el_conf_pass"][0]

    categorized_failures = {
        "denominator_note": (
            "confirmed_invisible / spatial_misalignment / "
            "audit_false_negative_chroma are rates over CLAIMED SIDES "
            f"(N={side_tot}); borderless_extent_failure is a rate over "
            f"BORDERLESS ink ELEMENTS (N={borderless_tot})."),
        "n_claimed_sides": side_tot,
        "n_borderless_elements": borderless_tot,
        "categories": {
            # (i) the boundary label-noise floor -- the ONLY category the
            # manuscript calls "label-noise"
            "confirmed_invisible": {
                "count": n_confirmed, "rate_over_sides": _r(n_confirmed, side_tot),
                "of": "claimed_sides",
                "note": "fails luminance AND per-channel chroma -- real "
                        "boundary label-noise floor",
            },
            # (ii)
            "spatial_misalignment": {
                "count": n_spatial, "rate_over_sides": _r(n_spatial, side_tot),
                "of": "claimed_sides",
                "note": "visible side localised beyond +/-%dpx band" % DISPLACE_FAIL,
            },
            # (iii) NOT a real error -- an artefact of the luminance-only test
            "audit_false_negative_chroma": {
                "count": n_fn_chroma, "rate_over_sides": _r(n_fn_chroma, side_tot),
                "of": "claimed_sides",
                "note": "fails luminance but PASSES per-channel chroma -- "
                        "chromatically visible, NOT a real annotation error",
            },
            # (iv)
            "borderless_extent_failure": {
                "count": n_borderless_fail,
                "rate_over_borderless_elements": _r(n_borderless_fail, borderless_tot),
                "of": "borderless_ink_elements",
                "note": "borderless ink box does not tightly bound its "
                        "re-measured ink (IoU < %.2f)" % BORDERLESS_IOU_FAIL,
            },
        },
        "audit_pass_rate": {
            "per_side": {
                "pass": n_side_audit_pass, "tot": side_tot,
                "rate": _r(n_side_audit_pass, side_tot),
                "note": "visible + chroma-rescued sides / all claimed sides "
                        "(chroma-rescued = audit_false_negative_chroma, not a "
                        "real error)",
            },
            "per_element_confirmed": {
                "pass": el_conf_pass, "tot": el_conf_tot,
                "rate": _r(el_conf_pass, el_conf_tot),
                "note": "fraction of bordered/partial elements with NO "
                        "confirmed-invisible side",
            },
        },
        "confirmed_invisible_rate_over_sides": _r(n_confirmed, side_tot),
        "aggregate_failure_rate_over_sides": _r(n_side_real_fail, side_tot),
        "aggregate_failure_note": (
            "aggregate independent audit FAILURE rate over claimed sides = "
            "(confirmed_invisible + spatial_misalignment) / claimed_sides; "
            "audit_false_negative_chroma is excluded because it is not a real "
            "annotation error. The borderless-extent failures are a separate "
            "per-element denominator (see above)."),
        "side_partition_check": {
            "visible": n_visible, "spatial_misalignment": n_spatial,
            "audit_false_negative_chroma": n_fn_chroma,
            "confirmed_invisible": n_confirmed,
            "sum": n_visible + n_spatial + n_fn_chroma + n_confirmed,
            "side_tot": side_tot,
        },
    }

    def strat(key):
        return {str(k): {"pass": v["pass"], "tot": v["tot"],
                         "rate": rate(v)}
                for k, v in sorted(agg[key].items(), key=lambda kv: str(kv[0]))
                if not (key == "overall")}

    summary = {
        "config": {
            "data": args.data, "split": args.split,
            "BAND_HALF": BAND_HALF, "TAU_LUM": TAU_LUM,
            "TAU_CHROMA": TAU_CHROMA,
            "PASS_FRAC": PASS_FRAC, "CORNER_TRIM": CORNER_TRIM,
            "ROUND_FRAC": ROUND_FRAC, "ROUND_CAP": ROUND_CAP,
            "MIN_SIDE_LEN": MIN_SIDE_LEN,
            "LOCALISE_SEARCH": LOCALISE_SEARCH,
            "DISPLACE_FAIL": DISPLACE_FAIL,
            "BORDERLESS_IOU_FAIL": BORDERLESS_IOU_FAIL,
            "FLAT_STD": FLAT_STD, "FLAT_PTP": FLAT_PTP,
            "luminance": "0.299R+0.587G+0.114B",
            "measured_on": "released post-nuisance PNGs",
            "independence": "no import from guidet.synth",
        },
        "n_screens": agg["screens"][0],
        "n_elements_seen": agg["el_total"][0],
        "n_missing_images": n_missing_img,
        "boundary_visibility": {
            "per_side": {"tot": side_tot, "pass": side_pass,
                         "fail": side_tot - side_pass,
                         "pass_rate": (side_pass / side_tot) if side_tot else None},
            "per_element": {"tot": el_vis_tot, "pass": el_vis_pass,
                            "fail": el_vis_tot - el_vis_pass,
                            "pass_rate": (el_vis_pass / el_vis_tot) if el_vis_tot else None},
        },
        "edge_localisation": {
            "tot": agg["disp_total"][0],
            "displaced_gt_%dpx" % DISPLACE_FAIL: agg["disp_fail"][0],
            "rate": (agg["disp_fail"][0] / agg["disp_total"][0]) if agg["disp_total"][0] else None,
            "abs_disp_hist_px": {str(k): agg["disp_hist"][k]
                                 for k in sorted(agg["disp_hist"])},
        },
        "borderless_extent": {
            "tot": borderless_tot,
            "pass": agg["borderless_pass"][0],
            "loose": borderless_tot - agg["borderless_pass"][0],
            "pass_rate": (agg["borderless_pass"][0] / borderless_tot) if borderless_tot else None,
            "mean_iou_box_vs_ink": (agg["iou_sum"][0] / borderless_tot) if borderless_tot else None,
            "note": "ink bbox RE-MEASURED from pixels (luminance threshold); "
                    "NOT compared to the released content box (that is circular).",
            "content_box_consistency": {
                "matched": agg["borderless_content_match"][0],
                "tot": agg["borderless_content_total"][0],
                "rate": (agg["borderless_content_match"][0] /
                         agg["borderless_content_total"][0])
                if agg["borderless_content_total"][0] else None,
                "note": "NON-independent internal-consistency figure: fraction "
                        "of borderless ink boxes byte-identical to a released "
                        "content ink box (expected 1.0 by construction).",
            },
        },
        "spurious_flat_boxes": {
            "count": agg["spurious_n"][0],
            "rate_over_elements": (agg["spurious_n"][0] / agg["el_total"][0]) if agg["el_total"][0] else None,
            "note": "approximate indicator (flat interior, no claimed boundary)",
        },
        "failure_categories": dict(cat_counts),
        "categorized_failures": categorized_failures,
        "stratified_visibility": {
            "by_boundary_type": strat("by_btype"),
            "by_class": strat("by_cls"),
            "by_archetype": strat("archetype"),
            "by_scale": strat("scale"),
            "by_theme": strat("theme"),
            "by_nuisance": strat("nuisance"),
            "by_era": strat("era"),
            "by_writing_system": strat("writing_system"),
            "by_depth": strat("by_depth"),
        },
    }
    json_path = os.path.join(args.out, "independent_audit_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # ----------------------------------------------------- LaTeX table
    tex_path = os.path.join(args.out, "audit_table.tex")
    write_latex(summary, tex_path)

    # ----------------------------------------------------- console report
    print()
    print(f"screens audited      : {summary['n_screens']}"
          f"  (missing images: {n_missing_img})")
    print(f"elements seen        : {summary['n_elements_seen']}")
    print(f"claimed sides scored : {side_tot}")
    print(f"per-SIDE   visibility: {side_pass}/{side_tot} = "
          f"{(side_pass/side_tot if side_tot else 0):.4%} pass")
    print(f"per-ELEMENT visibility: {el_vis_pass}/{el_vis_tot} = "
          f"{(el_vis_pass/el_vis_tot if el_vis_tot else 0):.4%} pass")
    print(f"flagged rows         : {len(rows)}")
    for c, n in cat_counts.most_common():
        print(f"   {c:22}: {n}")
    print(f"borderless IoU>= {BORDERLESS_IOU_FAIL}: "
          f"{agg['borderless_pass'][0]}/{borderless_tot} = "
          f"{(agg['borderless_pass'][0]/borderless_tot if borderless_tot else 0):.4%}"
          f"  mean IoU "
          f"{(agg['iou_sum'][0]/borderless_tot if borderless_tot else 0):.4f}")
    print(f"edge displaced >{DISPLACE_FAIL}px : {agg['disp_fail'][0]}/"
          f"{agg['disp_total'][0]}")
    print(f"flat spurious boxes  : {agg['spurious_n'][0]}")
    print()
    # ---- categorized failure breakdown (Task 3) -------------------------
    cf = summary["categorized_failures"]
    cats = cf["categories"]

    def _p(x):
        return "n/a" if x is None else f"{100*x:.4f}%"
    print("CATEGORIZED FAILURE BREAKDOWN (per claimed side unless noted):")
    print(f"  (i)   confirmed_invisible      : "
          f"{cats['confirmed_invisible']['count']:6d}  "
          f"{_p(cats['confirmed_invisible']['rate_over_sides'])}  "
          f"<-- boundary label-noise floor")
    print(f"  (ii)  spatial_misalignment     : "
          f"{cats['spatial_misalignment']['count']:6d}  "
          f"{_p(cats['spatial_misalignment']['rate_over_sides'])}")
    print(f"  (iii) audit_false_neg_chroma   : "
          f"{cats['audit_false_negative_chroma']['count']:6d}  "
          f"{_p(cats['audit_false_negative_chroma']['rate_over_sides'])}  "
          f"(not a real error)")
    print(f"  (iv)  borderless_extent_failure: "
          f"{cats['borderless_extent_failure']['count']:6d}  "
          f"{_p(cats['borderless_extent_failure']['rate_over_borderless_elements'])}"
          f"  (per borderless element)")
    print(f"  audit PASS rate (per side)     : "
          f"{_p(cf['audit_pass_rate']['per_side']['rate'])}  "
          f"({cf['audit_pass_rate']['per_side']['pass']}/"
          f"{cf['audit_pass_rate']['per_side']['tot']})")
    print(f"  CONFIRMED-INVISIBLE rate       : "
          f"{_p(cf['confirmed_invisible_rate_over_sides'])}  (label-noise floor)")
    print(f"  aggregate FAILURE rate (i+ii)  : "
          f"{_p(cf['aggregate_failure_rate_over_sides'])}")
    print(f"  side partition check (sum/tot) : "
          f"{cf['side_partition_check']['sum']}/{cf['side_partition_check']['side_tot']}")
    print()
    print("worst archetypes (per-element visibility):")
    av = [(k, rate(v), v["tot"]) for k, v in agg["archetype"].items()
          if v["tot"]]
    for k, rt, t in sorted(av, key=lambda x: x[1])[:6]:
        print(f"   {k:14} {rt:.4%}  (n={t})")
    print()
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(f"wrote {tex_path}")


def _pct(d):
    return "--" if not d["tot"] else f"{100*rate(d):.2f}"


def write_latex(summary, path):
    sv = summary["stratified_visibility"]
    pe = summary["boundary_visibility"]["per_element"]
    ps = summary["boundary_visibility"]["per_side"]
    bl = summary["borderless_extent"]
    cf = summary["categorized_failures"]

    def rows_from(d, order=None, top=None, label=lambda k: k):
        items = list(d.items())
        if order:
            items = [(k, d[k]) for k in order if k in d]
        else:
            items = sorted(items, key=lambda kv: kv[1]["rate"])
        if top:
            items = items[:top]
        out = []
        for k, v in items:
            out.append(f"{label(k)} & {v['tot']} & {100*v['rate']:.2f} \\\\")
        return out

    L = []
    L.append("% Auto-generated by scripts/independent_audit.py -- do not edit.")
    L.append("% Independent pixel-level GT audit (luminance, length-weighted,")
    L.append("% per-side, corner-aware) on the released post-nuisance PNGs.")
    L.append("\\begin{table}[t]")
    L.append("\\centering")
    L.append("\\small")
    L.append("\\begin{tabular}{lrr}")
    L.append("\\toprule")
    L.append("Stratum & $N$ & audit pass rate (\\%) \\\\")
    L.append("\\midrule")
    L.append("\\multicolumn{3}{l}{\\emph{Overall}} \\\\")
    L.append(f"all claimed sides & {ps['tot']} & "
             f"{100*ps['pass_rate']:.2f} \\\\")
    L.append(f"per element & {pe['tot']} & "
             f"{100*pe['pass_rate']:.2f} \\\\")
    L.append("\\midrule")
    L.append("\\multicolumn{3}{l}{\\emph{By boundary type}} \\\\")
    for r in rows_from(sv["by_boundary_type"],
                       order=["full", "partial", "borderless"]):
        L.append(r)
    L.append("\\midrule")
    # ALL FOUR display scales, in numeric order (Task 7).
    L.append("\\multicolumn{3}{l}{\\emph{By display scale}} \\\\")
    for r in rows_from(sv["by_scale"],
                       order=sorted(sv["by_scale"].keys(),
                                    key=lambda s: float(s)),
                       label=lambda k: f"$\\times${k}"):
        L.append(r)
    L.append("\\midrule")
    # BOTH capture-nuisance categories (Task 7).
    L.append("\\multicolumn{3}{l}{\\emph{By capture nuisance}} \\\\")
    for r in rows_from(sv["by_nuisance"], order=["clean", "nuisance"],
                       label=lambda k: ("none" if k == "clean" else "applied")):
        L.append(r)
    L.append("\\midrule")
    # Worst archetypes -- explicitly labelled as selected worst-performing
    # strata with small/uneven denominators (Task 7).
    L.append("\\multicolumn{3}{l}{\\emph{Selected worst-performing strata "
             "(archetype)}} \\\\")
    for r in rows_from(sv["by_archetype"], top=4):
        L.append(r)
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    bl_rate = bl["pass_rate"]
    bl_iou = bl["mean_iou_box_vs_ink"]
    cap = (
        "\\caption{Independent pixel-level audit of the released ground truth, "
        "re-measured directly from the post-nuisance PNGs by code that shares "
        "nothing with the generator's paint-time logic. A claimed boundary side "
        "\\emph{passes} when a luminance step $\\ge\\!8/255$ is present over "
        "$\\ge\\!50\\%$ of its (corner-trimmed) length, measured in a $\\pm2$\\,px "
        "band; an element passes when all its claimed sides pass. The "
        "\\emph{audit pass rate} column reports this per-element "
        "luminance-visibility pass rate (the per-side / per-element overall rows "
        "give the claimed-side and element totals). All four display scales and "
        "both capture-nuisance categories are shown; the final block lists the "
        "four worst-performing archetypes only -- these are \\emph{selected "
        "worst-performing strata} with small and uneven denominators ($N$) and "
        "are not representative of the dataset as a whole. "
        f"Borderless text/icon boxes enclose their ink at mean IoU "
        f"{bl_iou:.3f} "
        f"({100*bl_rate:.2f}\\% at IoU$\\ge${summary['config']['BORDERLESS_IOU_FAIL']}). "
        f"$N$ is the number of elements (or claimed sides) measured over "
        f"{summary['n_screens']} screens.}}")
    L.append(cap)
    L.append("\\label{tab:independent_audit}")
    L.append("\\end{table}")

    # ------------------------------------------------------------------ block 2
    # Categorized failure breakdown (the four manuscript categories).
    cats = cf["categories"]
    ci = cats["confirmed_invisible"]
    sm = cats["spatial_misalignment"]
    fn = cats["audit_false_negative_chroma"]
    bx = cats["borderless_extent_failure"]
    n_sides = cf["n_claimed_sides"]
    n_bl = cf["n_borderless_elements"]

    def pct(x):
        return "--" if x is None else f"{100*x:.3f}"

    L.append("")
    L.append("% --- Categorized failure breakdown (paste-ready) ---")
    L.append("\\begin{table}[t]")
    L.append("\\centering")
    L.append("\\small")
    L.append("\\begin{tabular}{lrrl}")
    L.append("\\toprule")
    L.append("Failure category & count & rate (\\%) & denominator \\\\")
    L.append("\\midrule")
    L.append("(i) confirmed invisible & "
             f"{ci['count']} & {pct(ci['rate_over_sides'])} & "
             f"claimed sides ($N{{=}}{n_sides}$) \\\\")
    L.append("(ii) spatial misalignment & "
             f"{sm['count']} & {pct(sm['rate_over_sides'])} & "
             f"claimed sides ($N{{=}}{n_sides}$) \\\\")
    L.append("(iii) audit false neg.\\ (chroma) & "
             f"{fn['count']} & {pct(fn['rate_over_sides'])} & "
             f"claimed sides ($N{{=}}{n_sides}$) \\\\")
    L.append("(iv) borderless extent & "
             f"{bx['count']} & {pct(bx['rate_over_borderless_elements'])} & "
             f"borderless elem.\\ ($N{{=}}{n_bl}$) \\\\")
    L.append("\\midrule")
    L.append("boundary label-noise floor (i only) & "
             f"{ci['count']} & "
             f"{pct(cf['confirmed_invisible_rate_over_sides'])} & "
             f"claimed sides \\\\")
    L.append("aggregate failure rate (i\\,+\\,ii) & "
             f"{ci['count'] + sm['count']} & "
             f"{pct(cf['aggregate_failure_rate_over_sides'])} & "
             f"claimed sides \\\\")
    L.append("audit pass rate (per side) & "
             f"{cf['audit_pass_rate']['per_side']['pass']} & "
             f"{pct(cf['audit_pass_rate']['per_side']['rate'])} & "
             f"claimed sides \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append(
        "\\caption{Categorized boundary-audit failure breakdown. Each claimed "
        "boundary side that fails the luminance visibility test is re-checked "
        "with an independent per-channel chroma test (max over R,G,B of "
        "$|$inside$-$outside$|$, same band and length-weighting): a side that "
        "passes chroma is an \\emph{audit false negative} (chromatically "
        "visible, low luminance contrast -- not a real annotation error), while "
        "a side that fails both is a \\emph{confirmed invisible} boundary. The "
        "\\emph{boundary label-noise floor} is category (i) alone; the "
        "\\emph{aggregate independent audit failure rate} is (i)$+$(ii) over "
        "claimed sides (category (iii) is excluded as it is not a real error, "
        "and (iv) is reported over a separate per-element denominator).}")
    L.append("\\label{tab:audit_failure_breakdown}")
    L.append("\\end{table}")

    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
