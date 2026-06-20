"""Convert WebUI(-elements) parquet shards into our dataset layout.

WebUI gives, per element, an ARIA role and boxes at the four CSS box-model
levels (content/padding/border/margin). We:
  * map the role onto our 13 classes,
  * use the BORDER box as the element box (the visible outer edge), and
  * derive HONEST per-side border supervision: a border is drawn on a side
    exactly where the border box extends past the padding box by >=1px.
This lets us train our corner/edge heads on real data without fabricating
boundary supervision (invariant 4 stays intact).

Output: <out>/images/<split>, <out>/labels/<split> (YOLO norm), <out>/gt/<split>
(sidecars with cls/box/border/sides/parent/id), <out>/data.yaml.

  RLPY scripts/convert_webui.py --inspect out/webui_raw/train/part-0.parquet
  RLPY scripts/convert_webui.py --src out/webui_raw/train --split train --out out/webui
"""
import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

CLASSES = ["navbar", "panel", "button", "input", "dropdown", "checkbox",
           "radio", "toggle", "slider", "progress", "label", "icon", "image"]
CIDX = {c: i for i, c in enumerate(CLASSES)}

ARIA_MAP = {
    "button": "button", "link": "button", "tab": "button", "menuitem": "button",
    "option": "button", "treeitem": "button", "disclosuretriangle": "button",
    "menuitemcheckbox": "checkbox", "menuitemradio": "radio",
    "textbox": "input", "searchbox": "input", "spinbutton": "input",
    "combobox": "dropdown", "listbox": "dropdown", "menu": "dropdown",
    "checkbox": "checkbox", "radio": "radio", "switch": "toggle",
    "slider": "slider", "scrollbar": "slider", "progressbar": "progress",
    "navigation": "navbar", "banner": "navbar", "menubar": "navbar",
    "toolbar": "navbar", "contentinfo": "navbar",
    "dialog": "panel", "alertdialog": "panel", "region": "panel",
    "article": "panel", "complementary": "panel", "form": "panel",
    "main": "panel", "tabpanel": "panel", "group": "panel", "search": "panel",
    "StaticText": "label", "paragraph": "label", "heading": "label",
    "LabelText": "label", "label": "label", "listitem": "label", "term": "label",
    "definition": "label", "caption": "label", "code": "label", "time": "label",
    "blockquote": "label", "cell": "label", "columnheader": "label",
    "rowheader": "label", "gridcell": "label", "DescriptionListTerm": "label",
    "DescriptionListDetail": "label", "mark": "label", "strong": "label",
    "emphasis": "label", "superscript": "label", "subscript": "label",
    "image": "image", "img": "image", "canvas": "image", "SvgRoot": "image",
    "figure": "image", "EmbeddedObject": "image", "video": "image",
    "graphics-symbol": "icon", "graphics-document": "image",
}


def role_to_cls(role, w, h):
    c = ARIA_MAP.get(role)
    if c == "image" and max(w, h) <= 40:
        return "icon"
    return c


def boxes_to_border(border, padding):
    """(box, border_bool, sides) from border/padding CSS boxes."""
    bx0, by0, bx1, by1 = border
    px0, py0, px1, py1 = padding
    top = (py0 - by0) >= 1.0
    left = (px0 - bx0) >= 1.0
    right = (bx1 - px1) >= 1.0
    bottom = (by1 - py1) >= 1.0
    sides = (top, right, bottom, left)
    full = all(sides)
    if full:
        return (bx0, by0, bx1, by1), True, None
    if any(sides):
        return (bx0, by0, bx1, by1), False, sides
    return (bx0, by0, bx1, by1), False, None


_WIDGET = {"button", "input", "dropdown", "checkbox", "radio", "toggle",
           "slider", "progress", "image", "icon"}


def best_role(lab):
    """labels[i] is a list of ARIA roles; pick the most actionable one
    (a 'link' should beat the generic 'StaticText' it co-occurs with)."""
    roles = [lab] if isinstance(lab, str) else [x for x in (lab or [])
                                                if isinstance(x, str)]
    mapped = [(r, ARIA_MAP.get(r)) for r in roles]
    for r, c in mapped:
        if c in _WIDGET:
            return r
    for r, c in mapped:
        if c in ("navbar", "panel"):
            return r
    for r, c in mapped:
        if c == "label":
            return r
    return roles[0] if roles else None


_INK = {"label", "button", "icon", "input"}


def convert(src_dir, split, out_dir, limit, min_area, tw, th):
    out = Path(out_dir)
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out / "gt" / split).mkdir(parents=True, exist_ok=True)
    n = 0
    from collections import Counter
    cls_hist, skipped_roles = Counter(), Counter()
    seen_res = Counter()
    for pqf in sorted(Path(src_dir).glob("*.parquet")):
        t = pq.read_table(pqf)
        cols = t.column_names
        for r in range(t.num_rows):
            if limit and n >= limit:
                break
            row = {c: t.column(c)[r].as_py() for c in cols}
            img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            W, H = img.size
            seen_res[(W, H)] += 1
            if (W, H) != (tw, th):      # one clean desktop resolution only
                continue
            labels = row.get("labels") or []
            border = row.get("borderBoxes") or []
            padding = row.get("paddingBoxes") or border
            content = row.get("contentBoxes") or border
            els, ink = [], []
            for i in range(len(border)):
                role = best_role(labels[i]) if i < len(labels) else None
                bx = border[i]
                if not bx or len(bx) < 4:
                    continue
                w, h = bx[2] - bx[0], bx[3] - bx[1]
                if w < 4 or h < 4 or w * h < min_area:
                    continue
                if bx[2] <= 0 or bx[3] <= 0 or bx[0] >= W or bx[1] >= H:
                    continue
                cls = role_to_cls(role, w, h)
                if cls is None:
                    skipped_roles[role] += 1
                    continue
                pad = padding[i] if i < len(padding) and padding[i] else bx
                box, bdr, sides = boxes_to_border(bx, pad)
                x0, y0 = max(0, box[0]), max(0, box[1])
                x1, y1 = min(W, box[2]), min(H, box[3])
                if x1 - x0 < 4 or y1 - y0 < 4:
                    continue
                cls_hist[cls] += 1
                els.append({"id": len(els), "cls": cls, "box": [x0, y0, x1, y1],
                            "border": bool(bdr),
                            "sides": list(sides) if sides else None,
                            "parent": None})
                if cls in _INK:
                    cb = content[i] if i < len(content) and content[i] else box
                    ix0, iy0 = max(0, cb[0]), max(0, cb[1])
                    ix1, iy1 = min(W, cb[2]), min(H, cb[3])
                    if ix1 - ix0 >= 2 and iy1 - iy0 >= 2:
                        ink.append([ix0, iy0, ix1, iy1])
            if len(els) < 4:
                continue
            stem = f"webui_{split}_{n:05d}"
            img.save(out / "images" / split / f"{stem}.png")
            lines = []
            for e in els:
                x0, y0, x1, y1 = e["box"]
                lines.append(f"{CIDX[e['cls']]} {(x0+x1)/2/W:.6f} "
                             f"{(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}")
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            (out / "gt" / split / f"{stem}.json").write_text(json.dumps(
                {"width": W, "height": H, "scale": 1.0,
                 "key": row.get("key_name"), "el": els, "content": ink}))
            n += 1
            if n % 500 == 0:
                print(f"  {n} screens converted...")
        if limit and n >= limit:
            break
    print("  resolutions seen:", dict(seen_res.most_common(8)))
    if not (out / "data.yaml").exists():
        (out / "data.yaml").write_text(
            f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
            + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    print(f"\n{split}: {n} screens -> {out}")
    print("top classes:", dict(cls_hist.most_common()))
    print("top SKIPPED roles:", dict(skipped_roles.most_common(15)))
    return n


def inspect(parquet):
    t = pq.read_table(parquet)
    print("columns:", t.column_names, "rows:", t.num_rows)
    row = {c: t.column(c)[0].as_py() for c in t.column_names}
    img = Image.open(io.BytesIO(row["image"]["bytes"]))
    print("image size:", img.size)
    for k in ("labels", "borderBoxes", "paddingBoxes"):
        v = row.get(k)
        print(f"{k}: type={type(v).__name__} len={len(v) if v else 0}; "
              f"sample[:3]={v[:3] if v else None}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect")
    ap.add_argument("--src")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="out/webui")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-area", type=float, default=80.0)
    ap.add_argument("--tw", type=int, default=1280, help="keep only this width")
    ap.add_argument("--th", type=int, default=720, help="keep only this height")
    a = ap.parse_args()
    if a.inspect:
        inspect(a.inspect)
    else:
        convert(a.src, a.split, a.out, a.limit, a.min_area, a.tw, a.th)
