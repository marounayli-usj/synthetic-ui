"""Real-screenshot eval-set builder (DESIGN.md sec.6, data roadmap item 2).

Renders real web pages with headless Chromium (a REAL engine: real font
rasterizer, compositor, CSS) and extracts EXACT ground truth from the DOM via
getBoundingClientRect/getComputedStyle. Boxes are pixel-exact; the HTML->13-class
mapping carries some noise (real pages are messier than our taxonomy), so the
robust headline metric downstream is class-AGNOSTIC AP -- "does a synthetic-only
detector localize real GUI elements at all". Output is our dataset layout
(images/val, labels/val YOLO-normalized, data.yaml) so guidet.eval consumes it
unchanged.

Run with the env that has playwright (base conda):
  /home/maroun/miniconda3/bin/python scripts/harvest_web.py --out out/real_eval
"""
import argparse
import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

# our taxonomy order (== out/dataset10k/data.yaml)
CLASSES = ["navbar", "panel", "button", "input", "dropdown", "checkbox",
           "radio", "toggle", "slider", "progress", "label", "icon", "image"]
CIDX = {c: i for i, c in enumerate(CLASSES)}

# Pages absent from generator design: a spread of real desktop-web UIs
# (docs, dashboards, forms, e-commerce, news, settings, gov/edu). Chosen to
# render without login; per-page failures are skipped.
SEED_URLS = [
    "https://en.wikipedia.org/wiki/Graphical_user_interface",
    "https://news.ycombinator.com/",
    "https://getbootstrap.com/docs/5.3/examples/dashboard/",
    "https://getbootstrap.com/docs/5.3/examples/checkout/",
    "https://getbootstrap.com/docs/5.3/examples/pricing/",
    "https://getbootstrap.com/docs/5.3/examples/album/",
    "https://getbootstrap.com/docs/5.3/examples/sign-in/",
    "https://getbootstrap.com/docs/5.3/examples/product/",
    "https://developer.mozilla.org/en-US/",
    "https://developer.mozilla.org/en-US/docs/Web/HTML/Element/input",
    "https://www.python.org/",
    "https://docs.python.org/3/",
    "https://pypi.org/",
    "https://github.com/pytorch/pytorch",
    "https://stackoverflow.com/questions",
    "https://www.gov.uk/",
    "https://www.w3.org/",
    "https://www.bbc.com/news",
    "https://arxiv.org/list/cs.CV/recent",
    "https://material.angular.io/components/categories",
]

# In-page extractor: returns {W,H,els:[{cls,box:[x0,y0,x1,y1]}]} in viewport px.
EXTRACT_JS = r"""
() => {
  const W = window.innerWidth, H = window.innerHeight;
  const out = [];
  const visible = (el, s) => {
    if (s.display==='none' || s.visibility==='hidden') return false;
    if (parseFloat(s.opacity||'1') < 0.1) return false;
    return true;
  };
  const hasBorder = (s) => {
    const w = ['Top','Right','Bottom','Left'].map(d=>parseFloat(s['border'+d+'Width'])||0);
    return w.some(x=>x>=1);
  };
  const classOf = (el, r) => {
    const tag = el.tagName.toLowerCase();
    const role = (el.getAttribute('role')||'').toLowerCase();
    const type = (el.getAttribute('type')||'').toLowerCase();
    if (role==='switch') return 'toggle';
    if (tag==='progress'||role==='progressbar') return 'progress';
    if ((tag==='input'&&type==='range')||role==='slider') return 'slider';
    if ((tag==='input'&&type==='checkbox')||role==='checkbox') return 'checkbox';
    if ((tag==='input'&&type==='radio')||role==='radio') return 'radio';
    if (tag==='select'||role==='combobox'||role==='listbox') return 'dropdown';
    if (tag==='textarea'||role==='textbox'||
        (tag==='input'&&['text','email','password','search','tel','url','number','date','',null].includes(type)))
        return 'input';
    if (tag==='button'||role==='button'||role==='tab'||role==='menuitem'||
        (tag==='input'&&['button','submit','reset'].includes(type))) return 'button';
    if (tag==='svg') return 'icon';
    if (tag==='img'||tag==='video'||tag==='canvas'||tag==='picture')
        return (Math.max(r.width,r.height)<=40) ? 'icon' : 'image';
    if (tag==='nav'||tag==='header'||role==='navigation'||role==='banner'||
        role==='toolbar'||role==='menubar') return 'navbar';
    if (tag==='dialog'||role==='dialog'||tag==='aside'||role==='tabpanel') return 'panel';
    if (['h1','h2','h3','h4','h5','h6','label'].includes(tag)) return 'label';
    return null;
  };
  const els = document.querySelectorAll('*');
  for (const el of els) {
    const s = getComputedStyle(el);
    if (!visible(el, s)) continue;
    const r = el.getBoundingClientRect();
    if (r.width<6 || r.height<6) continue;
    if (r.right<=0||r.bottom<=0||r.left>=W||r.top>=H) continue;  // offscreen
    let cls = classOf(el, r);
    if (!cls) {
      // text leaf -> label
      const leaf = el.children.length===0;
      const txt = (el.textContent||'').trim().length>0;
      if (leaf && txt && r.height<160 && r.width<W*0.98) cls='label';
    }
    if (!cls) continue;
    const x0=Math.max(0,r.left), y0=Math.max(0,r.top);
    const x1=Math.min(W,r.right), y1=Math.min(H,r.bottom);
    if (x1-x0<6 || y1-y0<6) continue;
    out.push({cls, box:[x0,y0,x1,y1], area:(x1-x0)*(y1-y0)});
  }
  return {W, H, els: out};
}
"""


def dedupe(els, iou=0.92):
    """Drop near-identical coincident-wrapper boxes (keep larger area first;
    same convention as our decode's invariant-2 dedupe)."""
    els = sorted(els, key=lambda e: -e["area"])
    kept = []
    for e in els:
        bx = e["box"]
        dup = False
        for k in kept:
            kx = k["box"]
            ix0, iy0 = max(bx[0], kx[0]), max(bx[1], kx[1])
            ix1, iy1 = min(bx[2], kx[2]), min(bx[3], kx[3])
            iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
            inter = iw * ih
            ua = e["area"] + k["area"] - inter
            if ua > 0 and inter / ua > iou and e["cls"] == k["cls"]:
                dup = True
                break
        if not dup:
            kept.append(e)
    return kept


def harvest(out_dir, urls, scrolls, scales, max_els):
    out = Path(out_dir)
    (out / "images" / "val").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "val").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    n = 0
    manifest = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for ui, url in enumerate(urls):
            for scale in scales:
                try:
                    ctx = browser.new_context(
                        viewport={"width": 1280, "height": 800},
                        device_scale_factor=scale)
                    pg = ctx.new_page()
                    pg.goto(url, wait_until="load", timeout=30000)
                    pg.wait_for_timeout(1500)
                    page_h = pg.evaluate("() => document.body.scrollHeight") or 800
                except Exception as e:
                    print(f"  SKIP {url} @{scale}x: {str(e)[:90]}")
                    try:
                        ctx.close()
                    except Exception:
                        pass
                    continue
                for si in range(scrolls):
                    y = si * 760
                    if si > 0 and y > page_h - 400:
                        break
                    try:
                        pg.evaluate(f"window.scrollTo(0, {y})")
                        pg.wait_for_timeout(400)
                        data = pg.evaluate(EXTRACT_JS)
                        els = dedupe(data["els"])
                        if len(els) < 5:
                            continue
                        els = els[:max_els]
                        stem = f"web_{ui:02d}_{int(scale*100):03d}_{si}"
                        pg.screenshot(path=str(out / "images" / "val" / f"{stem}.png"))
                        W, H = data["W"], data["H"]
                        lines, gt = [], []
                        for e in els:
                            x0, y0, x1, y1 = e["box"]
                            cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
                            bw, bh = (x1 - x0) / W, (y1 - y0) / H
                            ci = CIDX[e["cls"]]
                            lines.append(f"{ci} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                            gt.append({"cls": e["cls"], "box": [x0, y0, x1, y1]})
                        (out / "labels" / "val" / f"{stem}.txt").write_text("\n".join(lines))
                        (out / "gt" / f"{stem}.json").write_text(json.dumps(
                            {"url": url, "scale": scale, "W": W, "H": H, "el": gt}))
                        manifest.append({"stem": stem, "url": url, "scale": scale,
                                         "n_el": len(els)})
                        n += 1
                        print(f"  [{n}] {stem}: {len(els)} els  ({url[:50]})")
                    except Exception as e:
                        print(f"  err {url} s{si}: {str(e)[:80]}")
                try:
                    ctx.close()
                except Exception:
                    pass
        browser.close()
    # data.yaml + manifest
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/val\nval: images/val\nnames:\n" +
        "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"\nDONE: {n} screens -> {out}")
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/real_eval")
    ap.add_argument("--scrolls", type=int, default=4, help="viewport captures/page")
    ap.add_argument("--scales", default="1.0", help="comma device_scale_factors")
    ap.add_argument("--max-els", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0, help="cap #URLs (0=all)")
    a = ap.parse_args()
    urls = SEED_URLS[:a.limit] if a.limit else SEED_URLS
    scales = [float(s) for s in a.scales.split(",")]
    harvest(a.out, urls, a.scrolls, scales, a.max_els)
