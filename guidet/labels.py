"""Rasterise dense supervision targets from a GT element list.

All targets live on the stride-``s`` grid the model predicts on (default 4).
Returned dict (numpy float32):

* ``tl``, ``br``   - corner heatmaps, gaussian-splatted, exact peak cell = 1.0
* ``eh``, ``ev``   - horizontal / vertical edge maps (drawn borders only;
  elements with ``sides=(top,right,bottom,left)`` contribute only their
  drawn sides and never corners)
* ``m``            - content mask (text + icon "ink", 1px-shrunk)
* ``off``          - (4, h, w) sub-cell offsets [tl_dx, tl_dy, br_dx, br_dy]
* ``offmask``      - (2, h, w) where offsets are defined (tl peak, br peak)
* ``mx``           - hit-extent mask: filled over the FULL box of borderless
  elements (same 1px-shrunk raster as ``m``) - the learned route to hit
  targets whose ink does not fill the box. No eh/ev/corner supervision is
  fabricated (invariant 4): extent is contextual evidence.
* ``bex``          - (4, h, w) blob-extent sub-cell offsets
  [left, top, right, bottom], written on the perimeter cells of each
  borderless element's raster; ``bexmask`` (4, h, w) marks supervised cells.
  Convention: the value is the signed correction (in cells) to the raster
  boundary the blob decode would otherwise emit, so a 0 prediction
  reproduces the old stride-quantized box exactly:
      x0 = (cx_left  + bex[0]) * stride        x1 = (cx_right + 1 + bex[2]) * stride
      y0 = (cy_top   + bex[1]) * stride        y1 = (cy_bot  + 1 + bex[3]) * stride
  Values lie in (-0.75, 0.75) (the m-raster shrinks 1px per side, so the
  raster cell can sit one off the box-edge cell); the model head emits
  sigmoid*1.5 - 0.75 over the same range.

Corner convention: TL at (x0, y0), BR at (x1, y1) with x1/y1 exclusive, so a
decoded corner coordinate is ``(cell + offset) * stride`` in full-res pixels.
"""
from __future__ import annotations

import numpy as np


def _splat(a: np.ndarray, x: int, y: int, sigma: float, r: int = 5) -> None:
    h, w = a.shape
    x0, x1 = max(0, x - r), min(w, x + r + 1)
    y0, y1 = max(0, y - r), min(h, y + r + 1)
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1]
    g = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma * sigma))
    a[y0:y1, x0:x1] = np.maximum(a[y0:y1, x0:x1], g)


def make_targets(gt, W: int, H: int, stride: int = 4, sigma: float = 1.5) -> dict:
    gw, gh = W // stride, H // stride
    tl = np.zeros((gh, gw), np.float32)
    br = np.zeros((gh, gw), np.float32)
    eh = np.zeros((gh, gw), np.float32)
    ev = np.zeros((gh, gw), np.float32)
    m = np.zeros((gh, gw), np.float32)
    off = np.zeros((4, gh, gw), np.float32)
    offmask = np.zeros((2, gh, gw), np.float32)
    mx = np.zeros((gh, gw), np.float32)
    bex = np.zeros((4, gh, gw), np.float32)
    bexmask = np.zeros((4, gh, gw), np.float32)

    def clip(v: int, lim: int) -> int:
        return min(max(v, 0), lim - 1)

    def shrunk_raster(x0, y0, x1, y1):
        """The cell rect the ``m`` channel uses for a full-res box."""
        a = clip(int((x0 + 1) / stride), gw)
        b = clip(int((y0 + 1) / stride), gh)
        c = max(a + 1, min(int(np.ceil((x1 - 1) / stride)), gw))
        d = max(b + 1, min(int(np.ceil((y1 - 1) / stride)), gh))
        return a, b, c, d

    for e in gt.el:
        sides = e.get("sides")
        if not e["border"] and not sides:
            # borderless element: hit-extent fill + blob-extent offsets on
            # the perimeter of its (m-convention) raster. Children are
            # registered after parents, so nested writes favor the child.
            x0, y0, x1, y1 = e["box"]
            a, b, c, d = shrunk_raster(x0, y0, x1, y1)
            mx[b:d, a:c] = 1.0
            gx0, gy0 = x0 / stride, y0 / stride
            gx1, gy1 = x1 / stride, y1 / stride
            cl = np.clip
            bex[0, b:d, a] = cl(gx0 - a, -0.749, 0.749)        # left
            bex[1, b, a:c] = cl(gy0 - b, -0.749, 0.749)        # top
            bex[2, b:d, c - 1] = cl(gx1 - c, -0.749, 0.749)    # right
            bex[3, d - 1, a:c] = cl(gy1 - d, -0.749, 0.749)    # bottom
            bexmask[0, b:d, a] = 1.0
            bexmask[1, b, a:c] = 1.0
            bexmask[2, b:d, c - 1] = 1.0
            bexmask[3, d - 1, a:c] = 1.0
            continue
        x0, y0, x1, y1 = e["box"]
        gx0, gy0 = x0 / stride, y0 / stride
        gx1, gy1 = x1 / stride, y1 / stride
        cx0, cy0 = clip(int(gx0), gw), clip(int(gy0), gh)
        cx1, cy1 = clip(int(np.ceil(gx1)) - 1, gw), clip(int(np.ceil(gy1)) - 1, gh)
        if cx1 - cx0 < 1 or cy1 - cy0 < 1:
            continue
        if not e["border"]:
            # partially drawn boundary (underline input, tab indicator,
            # row separator): supervise only the drawn sides; no corners.
            top, right, bottom, left = sides
            if top:
                eh[cy0, cx0:cx1 + 1] = 1.0
            if bottom:
                eh[cy1, cx0:cx1 + 1] = 1.0
            if left:
                ev[cy0:cy1 + 1, cx0] = 1.0
            if right:
                ev[cy0:cy1 + 1, cx1] = 1.0
            continue
        eh[cy0, cx0:cx1 + 1] = 1.0
        eh[cy1, cx0:cx1 + 1] = 1.0
        ev[cy0:cy1 + 1, cx0] = 1.0
        ev[cy0:cy1 + 1, cx1] = 1.0
        _splat(tl, cx0, cy0, sigma)
        _splat(br, cx1, cy1, sigma)
        tl[cy0, cx0] = 1.0
        br[cy1, cx1] = 1.0
        off[0, cy0, cx0] = gx0 - cx0
        off[1, cy0, cx0] = gy0 - cy0
        off[2, cy1, cx1] = gx1 - cx1
        off[3, cy1, cx1] = gy1 - cy1
        offmask[0, cy0, cx0] = 1.0
        offmask[1, cy1, cx1] = 1.0

    for (x0, y0, x1, y1) in gt.content:
        a, b, c, d = shrunk_raster(x0, y0, x1, y1)
        m[b:d, a:c] = 1.0

    return dict(tl=tl, br=br, eh=eh, ev=ev, m=m, off=off, offmask=offmask,
                mx=mx, bex=bex, bexmask=bexmask)
