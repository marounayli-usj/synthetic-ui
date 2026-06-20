"""Zero-parameter box assembly from dense maps. Pure numpy, no torch.

Design invariants:
* No NMS. Nested elements are legitimate; we only deduplicate near-identical
  boxes (IoU > ``dedupe_iou``).
* The pairing stage deliberately over-generates (including "frankenboxes"
  built from corners of two different elements). Pruning those is the learned
  verifier's job, not geometry's.
* All boxes returned are full-resolution ``(x0, y0, x1, y1)``, x1/y1 exclusive.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    box: tuple            # full-res (x0, y0, x1, y1) floats
    score: float
    source: str           # "rect" | "blob" | "sided" | "band" | "cell" |
    #                       "cell_strip" | "cell_ink" | "hit"
    cls: str | None = None
    cls_score: float = 0.0
    sides: tuple = (0.0, 0.0, 0.0, 0.0)   # top, right, bottom, left edge evidence
    parent: int = -1      # index into the returned list, -1 = root


TUNABLE_KEYS = ("heat_thresh", "side_thresh", "min_sides", "mask_thresh",
                "topk_corners", "propose", "sided_cap", "band_cap")
# dedupe_iou is deliberately NOT tunable (invariant 2, test-guarded).


def load_decode_config(path) -> dict:
    """Decode kwargs from a tuned-thresholds JSON (scripts/tune_decode.py).
    Only whitelisted keys pass through; extra report fields are ignored."""
    import json
    from pathlib import Path
    cfg = json.loads(Path(path).read_text())
    return {k: cfg[k] for k in TUNABLE_KEYS if k in cfg}


# ------------------------------------------------------------- primitives ---
def _maxpool3(a: np.ndarray) -> np.ndarray:
    p = np.pad(a, 1, constant_values=-1.0)
    h, w = a.shape
    return np.max(np.stack([p[i:i + h, j:j + w]
                            for i in range(3) for j in range(3)]), axis=0)


def peaks(heat: np.ndarray, off_x: np.ndarray | None = None,
          off_y: np.ndarray | None = None, thresh: float = 0.3,
          topk: int = 300):
    """Local maxima of a heatmap. Returns continuous grid coords + cells."""
    mp = _maxpool3(heat)
    ys, xs = np.nonzero((heat >= mp) & (heat >= thresh))
    s = heat[ys, xs]
    order = np.argsort(-s)[:topk]
    ys, xs, s = ys[order], xs[order], s[order]
    fx = xs + (off_x[ys, xs] if off_x is not None else 0.0)
    fy = ys + (off_y[ys, xs] if off_y is not None else 0.0)
    return dict(fx=fx, fy=fy, score=s, cx=xs, cy=ys)


def integrals(eh: np.ndarray, ev: np.ndarray):
    """Row-cumsum of eh and column-cumsum of ev, zero-padded for O(1) sums."""
    Sh = np.zeros((eh.shape[0], eh.shape[1] + 1), np.float32)
    Sh[:, 1:] = np.cumsum(eh, axis=1)
    Sv = np.zeros((ev.shape[0] + 1, ev.shape[1]), np.float32)
    Sv[1:, :] = np.cumsum(ev, axis=0)
    return Sh, Sv


def side_scores(Sh, Sv, x0: int, y0: int, x1: int, y1: int):
    """Mean edge evidence along the four sides of a cell box (inclusive)."""
    w, h = x1 - x0 + 1, y1 - y0 + 1
    top = (Sh[y0, x1 + 1] - Sh[y0, x0]) / w
    bot = (Sh[y1, x1 + 1] - Sh[y1, x0]) / w
    lef = (Sv[y1 + 1, x0] - Sv[y0, x0]) / h
    rig = (Sv[y1 + 1, x1] - Sv[y0, x1]) / h
    return float(top), float(rig), float(bot), float(lef)


# ----------------------------------------------------------------- pairing --
def pair_corners(tlp: dict, brp: dict, Sh, Sv, stride: int = 4,
                 min_cells: int = 1, side_thresh: float = 0.5,
                 min_sides: int = 3, max_boxes: int = 1500):
    """TL x BR pairing with O(1) perimeter scoring. Over-generates by design."""
    out = []
    for i in range(len(tlp["score"])):
        ok = ((brp["cx"] >= tlp["cx"][i] + min_cells) &
              (brp["cy"] >= tlp["cy"][i] + min_cells))
        for j in np.nonzero(ok)[0]:
            t, r, b, l = side_scores(Sh, Sv, int(tlp["cx"][i]), int(tlp["cy"][i]),
                                     int(brp["cx"][j]), int(brp["cy"][j]))
            sides = (t, r, b, l)
            if sum(s >= side_thresh for s in sides) < min_sides:
                continue
            g = (t + r + b + l) / 4.0
            score = float(tlp["score"][i] * brp["score"][j]) * (0.5 + 0.5 * g)
            box = (tlp["fx"][i] * stride, tlp["fy"][i] * stride,
                   brp["fx"][j] * stride, brp["fy"][j] * stride)
            out.append(Detection(box=box, score=score, source="rect", sides=sides))
    out.sort(key=lambda d: -d.score)
    return out[:max_boxes]


# ------------------------------------------------------------------- blobs --
def blobs(mask: np.ndarray, stride: int = 4, thresh: float = 0.5,
          min_cells: int = 2, max_blobs: int = 800):
    """4-connected components of the content mask -> borderless-element boxes."""
    m = mask >= thresh
    h, w = m.shape
    lab = np.zeros((h, w), np.int32)
    out, cur = [], 0
    for sy in range(h):
        for sx in range(w):
            if not m[sy, sx] or lab[sy, sx]:
                continue
            cur += 1
            lab[sy, sx] = cur
            q = deque([(sy, sx)])
            x0 = x1 = sx
            y0 = y1 = sy
            n = 0
            val = 0.0
            while q:
                cy, cx = q.popleft()
                n += 1
                val += float(mask[cy, cx])
                x0, x1 = min(x0, cx), max(x1, cx)
                y0, y1 = min(y0, cy), max(y1, cy)
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = cur
                        q.append((ny, nx))
            if n >= min_cells:
                box = (x0 * stride, y0 * stride, (x1 + 1) * stride, (y1 + 1) * stride)
                out.append(Detection(box=box, score=val / n, source="blob"))
    out.sort(key=lambda d: -d.score)
    return out[:max_blobs]


# ----------------------------------------- proposals (zero-param extension) --
# Mechanisms A+B from out/analysis/design_decode.md: recover the two
# structural recall holes (partial-sided elements, borderless hit targets)
# from evidence the base decode already computes. Score capping is
# load-bearing: ``sided`` scores are <= sided_cap and band/cell scores are
# exactly band_cap, while GT-map rect/blob scores are ~1.0 - dedupe can never
# replace a paired rect (with its sub-cell offsets) by a quantized proposal.

def sided_proposals(maps: dict, Sh, Sv, stride: int = 4,
                    side_thresh: float = 0.5, heat_thresh: float = 0.3,
                    mask_thresh: float = 0.5, min_run: int = 2,
                    search_up: int = 8, max_band: int = 40, gap_tol: int = 1,
                    max_out: int = 64, score_cap: float = 0.5):
    """Mechanism A - lone-edge reflection. A maximal horizontal run in ``eh``
    carrying no TL/BR corner peak is a drawn side (per-side supervision never
    rasterizes corners), not a bordered element's edge. The run gives exact
    x0/x1/y1; y0 comes from reflecting the bottom ink gap above the run (GUI
    text is vertically centered in its hit box). Generator currently emits
    bottom sides only; add the symmetric top-side variant (reflect downward)
    if the data ever contains sides[0]."""
    eh, tl, br = maps["eh"], maps["tl"], maps["br"]
    ink = maps["m"] >= mask_thresh
    H, W = eh.shape
    strong = eh >= side_thresh
    out = []
    for y in range(H):
        row = strong[y]
        x = 0
        while x < W:
            if not row[x]:
                x += 1
                continue
            xa = x
            while x < W and row[x]:
                x += 1
            xb = x - 1
            if xb - xa + 1 < min_run:
                continue
            lo, hi = max(0, xa - 1), min(W, xb + 2)
            # corner-claimed run = a bordered element's edge; already paired
            if tl[y, lo:hi].max() >= heat_thresh or br[y, lo:hi].max() >= heat_thresh:
                continue
            cols = slice(xa, xb + 1)
            # nearest ink band above the run, restricted to the run's columns
            ink_bot = ink_top = -1
            gap = 0
            for yy in range(y - 1, max(-1, y - max_band), -1):
                has = bool(ink[yy, cols].any())
                if ink_bot < 0:
                    if has:
                        ink_bot = ink_top = yy
                    elif (y - 1) - yy + 1 >= search_up:
                        break
                else:
                    if has:
                        ink_top = yy
                        gap = 0
                    else:
                        gap += 1
                        if gap > gap_tol:
                            break
            if ink_bot < 0:
                continue
            y0 = max(0, ink_top - (y - ink_bot))      # reflected top
            if y - y0 < 1:
                continue
            ev_mean = float(eh[y, cols].mean())
            out.append(Detection(
                box=(xa * stride, y0 * stride, (xb + 1) * stride, (y + 1) * stride),
                score=score_cap * ev_mean, source="sided",
                sides=side_scores(Sh, Sv, xa, y0, xb, y)))
    out.sort(key=lambda d: -d.score)
    return out[:max_out]


def _cluster_1d(items: list, lo_i: int, hi_i: int, frac: float = 0.4):
    """Cluster boxes by interval overlap on one axis (> frac of min height)."""
    items = sorted(items, key=lambda b: b[lo_i])
    clusters: list[dict] = []
    for b in items:
        placed = False
        for cl in clusters:
            o = min(cl["hi"], b[hi_i]) - max(cl["lo"], b[lo_i])
            if o > frac * min(cl["hi"] - cl["lo"], b[hi_i] - b[lo_i]):
                cl["lo"] = min(cl["lo"], b[lo_i])
                cl["hi"] = max(cl["hi"], b[hi_i])
                cl["mem"].append(b)
                placed = True
                break
        if not placed:
            clusters.append({"lo": b[lo_i], "hi": b[hi_i], "mem": [b]})
    return clusters


def band_proposals(containers, atoms, min_side: float = 24,
                   max_atoms: int = 80, max_out: int = 600):
    """Mechanism B - container banding + gap splitting. Inside each container
    (decoded rects + sided proposals), cluster interior atoms (blobs + rects)
    into row bands by y-interval overlap; band y-extent from pitch midpoints
    between adjacent rows (clipped to the container); then split each band at
    x-gaps into cell candidates. Three y-variants per cell are kept - each has
    a measured, disjoint catch (design_decode.md §1):
      cell        band y (pitch midpoints)        - list/sidebar rows
      cell_strip  full container y (single row)   - tabs / menubar items
      cell_ink    member-union y                  - rows pinned by a sibling
    Returns (box, kind) tuples; the caller wraps them into Detections."""
    out = []
    A = np.asarray(atoms, np.float32).reshape(-1, 4)
    if len(A) == 0:
        return out
    aa = np.maximum((A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]), 1e-9)
    for C in containers:
        cx0, cy0, cx1, cy1 = C
        if cx1 - cx0 < min_side or cy1 - cy0 < min_side:
            continue
        ix0 = np.maximum(A[:, 0], cx0)
        iy0 = np.maximum(A[:, 1], cy0)
        ix1 = np.minimum(A[:, 2], cx1)
        iy1 = np.minimum(A[:, 3], cy1)
        inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
        ca = (cx1 - cx0) * (cy1 - cy0)
        sel = (inter / aa >= 0.7) & (aa < 0.5 * ca)
        mem = [tuple(b) for b in A[sel]]
        if not (2 <= len(mem) <= max_atoms):
            continue
        rows = _cluster_1d(mem, 1, 3)
        rows.sort(key=lambda r: (r["lo"] + r["hi"]) / 2)
        n = len(rows)
        gaps = [rows[i + 1]["lo"] - rows[i]["hi"] for i in range(n - 1)]
        half = (float(np.median(gaps)) / 2 if gaps else 0.0)
        for i, r in enumerate(rows):
            top = (rows[i - 1]["hi"] + r["lo"]) / 2 if i > 0 \
                else max(cy0, r["lo"] - half)
            bot = (r["hi"] + rows[i + 1]["lo"]) / 2 if i < n - 1 \
                else min(cy1, r["hi"] + half)
            if n > 1:                       # row band spanning the container
                out.append(((cx0, top, cx1, bot), "band"))
            xcl = _cluster_1d(r["mem"], 0, 2)
            xcl.sort(key=lambda c: c["lo"])
            k = len(xcl)
            if k < 2:
                continue
            xg = [xcl[j + 1]["lo"] - xcl[j]["hi"] for j in range(k - 1)]
            xh = float(np.median(xg)) / 2
            for j, c in enumerate(xcl):
                x0 = (xcl[j - 1]["hi"] + c["lo"]) / 2 if j > 0 \
                    else max(cx0, c["lo"] - xh)
                x1 = (c["hi"] + xcl[j + 1]["lo"]) / 2 if j < k - 1 \
                    else min(cx1, c["hi"] + xh)
                out.append(((x0, top, x1, bot), "cell"))
                if n == 1:                  # single-row strip: tabs/menubar
                    out.append(((x0, cy0, x1, cy1), "cell_strip"))
                out.append(((x0, r["lo"], x1, r["hi"]), "cell_ink"))
    return out[:max_out]


# -------------------------------------------------- blob-extent refinement --
def bex_snap(box, bex: np.ndarray, stride: int = 4):
    """Refine a cell-quantized blob box off the 4px lattice using the bex
    channels (see labels.py for the convention: value = signed correction in
    cells to the raster boundary; an unsupervised/zero prediction reproduces
    the input box exactly). Falls back to the input box if snapping would
    invert an axis."""
    _, gh, gw = bex.shape
    xa = int(np.clip(box[0] // stride, 0, gw - 1))
    ya = int(np.clip(box[1] // stride, 0, gh - 1))
    xb = int(np.clip(np.ceil(box[2] / stride) - 1, xa, gw - 1))
    yb = int(np.clip(np.ceil(box[3] / stride) - 1, ya, gh - 1))
    x0 = (xa + float(bex[0, ya:yb + 1, xa].mean())) * stride
    y0 = (ya + float(bex[1, ya, xa:xb + 1].mean())) * stride
    x1 = (xb + 1 + float(bex[2, ya:yb + 1, xb].mean())) * stride
    y1 = (yb + 1 + float(bex[3, yb, xa:xb + 1].mean())) * stride
    if x1 - x0 < 1.0 or y1 - y0 < 1.0:
        return box
    return (x0, y0, x1, y1)


def hit_proposals(mxm: np.ndarray, m_blobs: list[Detection], Sh, Sv,
                  stride: int = 4, mask_thresh: float = 0.5,
                  ioa: float = 0.7, score_cap: float = 0.25,
                  max_out: int = 400) -> list[Detection]:
    """Blobs of the mx (hit-extent) channel, accepted only when they contain
    an ink blob (>= ``ioa`` of the ink blob's area inside) - free-standing
    hairlines / empty regions stay hard negatives. Scores are capped so an
    overlapping rect/ink blob always wins dedupe."""
    out = []
    gh, gw = mxm.shape
    for d in blobs(mxm, stride=stride, thresh=mask_thresh, max_blobs=max_out):
        x0, y0, x1, y1 = d.box
        ok = False
        for mb in m_blobs:
            bx0, by0, bx1, by1 = mb.box
            inter = (max(0.0, min(x1, bx1) - max(x0, bx0))
                     * max(0.0, min(y1, by1) - max(y0, by0)))
            if inter / max(1e-9, (bx1 - bx0) * (by1 - by0)) >= ioa:
                ok = True
                break
        if not ok:
            continue
        cx0, cy0, cx1, cy1 = _cell_box(d.box, stride, gw, gh)
        out.append(Detection(box=d.box, score=score_cap * d.score,
                             source="hit",
                             sides=side_scores(Sh, Sv, cx0, cy0, cx1, cy1)))
    return out


# ------------------------------------------------------- dedupe + hierarchy --
def iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ab - inter)


def dedupe(dets: list[Detection], dedupe_iou: float = 0.92) -> list[Detection]:
    """Suppress only near-identical boxes. Nesting survives (this is NOT NMS).
    Greedy in descending score order (vectorized IoU against the kept set - 
    identical semantics to the scalar loop)."""
    dets = sorted(dets, key=lambda d: -d.score)
    kept: list[Detection] = []
    kb = np.empty((len(dets), 4), np.float32)
    ka = np.empty(len(dets), np.float32)
    n = 0
    for d in dets:
        b = d.box
        ab = (b[2] - b[0]) * (b[3] - b[1])
        if n:
            ix0 = np.maximum(kb[:n, 0], b[0])
            iy0 = np.maximum(kb[:n, 1], b[1])
            ix1 = np.minimum(kb[:n, 2], b[2])
            iy1 = np.minimum(kb[:n, 3], b[3])
            inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
            if (inter / np.maximum(ka[:n] + ab - inter, 1e-9)).max() >= dedupe_iou:
                continue
        kept.append(d)
        kb[n] = b
        ka[n] = ab
        n += 1
    return kept


def assign_parents(dets: list[Detection], ioa: float = 0.9) -> list[Detection]:
    """Parent = smallest detection containing >= ``ioa`` of the child's area."""
    def area(d):
        return max(1e-6, (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))

    order = sorted(range(len(dets)), key=lambda i: area(dets[i]))
    for oi, i in enumerate(order):
        a = dets[i]
        aa = area(a)
        best, best_area = -1, np.inf
        for j in order[oi + 1:]:
            b = dets[j]
            ix0, iy0 = max(a.box[0], b.box[0]), max(a.box[1], b.box[1])
            ix1, iy1 = min(a.box[2], b.box[2]), min(a.box[3], b.box[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            ba = area(b)
            if inter / aa >= ioa and ba > aa and ba < best_area:
                best, best_area = j, ba
        dets[i].parent = best
    return dets


# --------------------------------------------------------------- pipeline ---
def _cell_box(box, stride: int, gw: int, gh: int):
    """Full-res box -> inclusive cell rect (cx0, cy0, cx1, cy1), clipped."""
    cx0 = int(np.clip(box[0] // stride, 0, gw - 1))
    cy0 = int(np.clip(box[1] // stride, 0, gh - 1))
    cx1 = int(np.clip(np.ceil(box[2] / stride) - 1, cx0, gw - 1))
    cy1 = int(np.clip(np.ceil(box[3] / stride) - 1, cy0, gh - 1))
    return cx0, cy0, cx1, cy1


def detect_from_maps(maps: dict, stride: int = 4, heat_thresh: float = 0.3,
                     side_thresh: float = 0.5, min_sides: int = 3,
                     mask_thresh: float = 0.5, topk_corners: int = 300,
                     dedupe_iou: float = 0.92, propose: bool = True,
                     sided_cap: float = 0.5,
                     band_cap: float = 0.25) -> list[Detection]:
    """Maps (sigmoided, numpy, stride-s grid) -> deduped detections + tree.

    ``maps`` needs keys tl, br, eh, ev, m, off (4,h,w). Works on ground-truth
    targets (see tests) and on model predictions alike. With ``propose=True``
    (default) the zero-param extension (design_decode.md) adds lone-edge
    "sided" proposals and container band/cell proposals; their scores are
    capped (<= sided_cap / == band_cap) so they can never displace a paired
    rect in dedupe - the GT round-trip contract is unchanged. Optional keys
    ``bex`` (blob-extent offsets: snaps blob/hit boxes off the 4px lattice)
    and ``mx`` (hit-extent mask: ink-gated "hit" proposals) are used when
    present (design_model.md "common additions").
    """
    off = maps["off"]
    bex = maps.get("bex")
    tlp = peaks(maps["tl"], off[0], off[1], heat_thresh, topk_corners)
    brp = peaks(maps["br"], off[2], off[3], heat_thresh, topk_corners)
    Sh, Sv = integrals(maps["eh"], maps["ev"])
    rects = pair_corners(tlp, brp, Sh, Sv, stride=stride,
                         side_thresh=side_thresh, min_sides=min_sides)
    blbs = blobs(maps["m"], stride=stride, thresh=mask_thresh)
    gh, gw = maps["eh"].shape
    extra: list[Detection] = []
    if propose:
        kept_rects = dedupe(rects, dedupe_iou)
        sided = sided_proposals(maps, Sh, Sv, stride=stride,
                                side_thresh=side_thresh,
                                heat_thresh=heat_thresh,
                                mask_thresh=mask_thresh, score_cap=sided_cap)
        containers = [d.box for d in kept_rects] + [d.box for d in sided]
        atoms = [d.box for d in blbs] + [d.box for d in kept_rects]
        for box, kind in band_proposals(containers, atoms):
            cx0, cy0, cx1, cy1 = _cell_box(box, stride, gw, gh)
            extra.append(Detection(
                box=box, score=band_cap, source=kind,
                sides=side_scores(Sh, Sv, cx0, cy0, cx1, cy1)))
        extra = sided + extra
        if maps.get("mx") is not None:
            extra += hit_proposals(maps["mx"], blbs, Sh, Sv, stride=stride,
                                   mask_thresh=mask_thresh,
                                   score_cap=band_cap)
    if bex is not None:  # sub-cell refinement of cell-quantized boxes
        for d in blbs + extra:
            if d.source in ("blob", "hit"):
                d.box = bex_snap(d.box, bex, stride)
    dets = dedupe(rects + blbs + extra, dedupe_iou)
    return assign_parents(dets)
