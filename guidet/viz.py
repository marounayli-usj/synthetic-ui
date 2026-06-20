"""Visualisation helpers (PIL only) for demos, training progress, inference."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .synth import load_font

PALETTE = {
    "navbar": (124, 77, 255), "panel": (140, 140, 140),
    "button": (33, 118, 255), "input": (0, 158, 132),
    "dropdown": (0, 173, 196), "checkbox": (255, 140, 26),
    "radio": (210, 120, 0), "toggle": (233, 30, 140),
    "slider": (229, 57, 53), "progress": (141, 110, 99),
    "label": (67, 160, 71), "icon": (171, 71, 188),
    "image": (128, 128, 0), None: (90, 90, 90),
    "rect": (33, 118, 255), "blob": (67, 160, 71),
    "sided": (255, 140, 26), "band": (158, 158, 158), "cell": (0, 173, 196),
    "cell_strip": (0, 173, 196), "cell_ink": (0, 173, 196),
    "hit": (233, 30, 140),
}
CAP_FONT = load_font(15, True)


def overlay_gt(img: Image.Image, gt) -> Image.Image:
    im = Image.blend(img.convert("RGB"),
                     Image.new("RGB", img.size, (255, 255, 255)), 0.45)
    d = ImageDraw.Draw(im)
    for e in sorted(gt.el, key=lambda e: -(e["box"][2] - e["box"][0])
                    * (e["box"][3] - e["box"][1])):
        d.rectangle(e["box"], outline=PALETTE[e["cls"]], width=2)
    return im


def overlay_detections(img: Image.Image, dets) -> Image.Image:
    im = Image.blend(img.convert("RGB"),
                     Image.new("RGB", img.size, (255, 255, 255)), 0.45)
    d = ImageDraw.Draw(im)
    for det in sorted(dets, key=lambda x: -(x.box[2] - x.box[0])
                      * (x.box[3] - x.box[1])):
        col = PALETTE.get(det.cls, PALETTE.get(det.source, PALETTE[None]))
        d.rectangle([round(v) for v in det.box], outline=col, width=2)
    return im


def map_rgb(a: np.ndarray, color) -> Image.Image:
    al = np.clip(a, 0, 1)[..., None]
    out = (np.array([255, 255, 255], float) * (1 - al)
           + np.array(color, float) * al)
    return Image.fromarray(out.astype(np.uint8))


def corners_rgb(tl: np.ndarray, br: np.ndarray) -> Image.Image:
    a = np.clip(tl, 0, 1)[..., None]
    b = np.clip(br, 0, 1)[..., None]
    out = np.full(tl.shape + (3,), 255.0)
    out = out * (1 - a) + np.array([0, 150, 136], float) * a
    out = out * (1 - b) + np.array([230, 81, 0], float) * b
    return Image.fromarray(out.astype(np.uint8))


def panelize(canvas: Image.Image, img: Image.Image, x: int, y: int, w: int,
             caption: str, font=None) -> int:
    h = int(img.height * w / img.width)
    canvas.paste(img.resize((w, h)), (x, y))
    d = ImageDraw.Draw(canvas)
    d.rectangle((x, y, x + w - 1, y + h - 1), outline=(200, 200, 200))
    d.text((x, y + h + 6), caption, font=font or CAP_FONT, fill=(40, 40, 40))
    return h + 28


def legend(canvas: Image.Image, x0: int, y: int, keys=None) -> int:
    d = ImageDraw.Draw(canvas)
    f = load_font(12)
    x = x0
    for cls, col in PALETTE.items():
        if not isinstance(cls, str) or cls in ("rect", "blob"):
            continue
        if keys is not None and cls not in keys:
            continue
        iw = 22 + int(f.getlength(cls)) + 16
        if x + iw > canvas.width - x0:
            x = x0
            y += 20
        d.rectangle((x, y + 2, x + 13, y + 13), fill=col)
        d.text((x + 18, y), cls, font=f, fill=(40, 40, 40))
        x += iw
    return y + 22


def maps_panel(maps: dict, width_each: int = 300) -> Image.Image:
    """Render tl/br + eh + ev + m (+ mx) maps side by side (training progress)."""
    gut = 10
    ims = [corners_rgb(maps["tl"], maps["br"]),
           map_rgb(maps["ev"], (180, 30, 30)),
           map_rgb(maps["eh"], (30, 60, 180)),
           map_rgb(maps["m"], (60, 60, 60))]
    if "mx" in maps:
        ims.append(map_rgb(maps["mx"], (150, 90, 0)))
    h = int(ims[0].height * width_each / ims[0].width)
    canvas = Image.new("RGB", (len(ims) * width_each + (len(ims) + 1) * gut,
                               h + 2 * gut), (246, 246, 246))
    for i, im in enumerate(ims):
        canvas.paste(im.resize((width_each, h)),
                     (gut + i * (width_each + gut), gut))
    return canvas
