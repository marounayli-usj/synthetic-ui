"""Task 5 - recompute the distribution tables DIRECTLY from the stored sidecar
fields (no re-rendering), and emit reproducible LaTeX.

* element-level (Table 2 class shares, Table 6 boundary/size/depth/state, and a
  new per-class box-size table, plus the stride-4 corner-collision rate) is read
  from the released v1 sidecars (gt/), which already carry every field these
  tables need (cls, box, border, sides, parent, meta.state).
* screen-level (Table 5: archetype/tone/era/scale/writing-system/nuisance) is
  read from the v2 provenance block (gt_v2/), removing the earlier
  "re-rendered 12k seeds" workaround - the provenance is now a stored field.

  python scripts/dist_tables.py --data out/dataset100k --elem-sample 20000
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def iter_sidecars(d, limit):
    files = sorted(Path(d).rglob("*.json"))
    if limit and len(files) > limit:
        files = files[::len(files) // limit][:limit]
    for f in files:
        try:
            yield json.loads(f.read_text())
        except Exception:
            continue


def element_level(gt_dir, limit):
    cls = Counter()
    boundary = Counter()
    sizebin = Counter()
    depth = Counter()
    state = Counter()
    per_cls_minwh = {}
    minwh_all = []
    tl_cells = 0
    tl_collide = 0
    br_cells = 0
    br_collide = 0
    n_screens = 0
    n_el = 0
    for gj in iter_sidecars(gt_dir, limit):
        n_screens += 1
        el = gj.get("el", [])
        by_id = {e["id"]: e for e in el}
        tl, br = set(), set()
        for e in el:
            n_el += 1
            c = e["cls"]
            cls[c] += 1
            x0, y0, x1, y1 = e["box"]
            mn = min(x1 - x0, y1 - y0)
            minwh_all.append(mn)
            per_cls_minwh.setdefault(c, []).append(mn)
            # boundary type
            if e["border"]:
                boundary["bordered"] += 1
            elif e["sides"]:
                boundary["partial"] += 1
            else:
                boundary["borderless"] += 1
            # size bin (min dim)
            b = ("<16" if mn < 16 else "16-32" if mn < 32 else "32-64"
                 if mn < 64 else "64-128" if mn < 128 else ">=128")
            sizebin[b] += 1
            # depth via parent chain
            dd, p, guard = 0, e["parent"], 0
            while p is not None and guard < 20:
                dd += 1
                p = by_id.get(p, {}).get("parent")
                guard += 1
            depth[min(dd, 5)] += 1
            # state
            st = (e.get("meta") or {}).get("state")
            if st:
                state[st] += 1
            # stride-4 corner cells (collision = two same-type corners in 1 cell)
            tlc = (x0 // 4, y0 // 4)
            brc = ((x1 - 1) // 4, (y1 - 1) // 4)
            tl_cells += 1
            br_cells += 1
            if tlc in tl:
                tl_collide += 1
            tl.add(tlc)
            if brc in br:
                br_collide += 1
            br.add(brc)
    return dict(cls=cls, boundary=boundary, sizebin=sizebin, depth=depth,
                state=state, per_cls_minwh=per_cls_minwh, minwh_all=minwh_all,
                n_screens=n_screens, n_el=n_el,
                tl_collide=tl_collide, tl_cells=tl_cells,
                br_collide=br_collide, br_cells=br_cells)


def screen_level(v2_dir, limit):
    arche = Counter(); tone = Counter(); era = Counter()
    scale = Counter(); script = Counter(); nz = Counter()
    n = 0
    for gj in iter_sidecars(v2_dir, limit):
        p = gj.get("provenance")
        if not p:
            continue
        n += 1
        arche[p.get("archetype")] += 1
        tone[p.get("theme_tone")] += 1
        era[p.get("era")] += 1
        scale[p.get("display_scale")] += 1
        script[p.get("writing_system")] += 1
        nz["fired" if p.get("capture_nuisance") else "none"] += 1
    return dict(arche=arche, tone=tone, era=era, scale=scale, script=script,
                nz=nz, n=n)


def pct(c, tot):
    return f"{100 * c / max(1, tot):.1f}\\%"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="out/dataset100k")
    ap.add_argument("--elem-sample", type=int, default=20000,
                    help="max sidecars for element-level (0 = all)")
    ap.add_argument("--screen-sample", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.data)
    out = root.parent / "dist"
    out.mkdir(exist_ok=True)

    el = element_level(root / "gt", a.elem_sample)
    sc = screen_level(root / "gt_v2", a.screen_sample)

    print(f"element-level over {el['n_screens']} screens / {el['n_el']} elements")
    print(f"screen-level over {sc['n']} v2 sidecars (stored provenance)")

    # boundary
    tot = el["n_el"]
    print("\nboundary:", {k: pct(v, tot) for k, v in el["boundary"].items()})
    print("sizebin:", {k: pct(el["sizebin"][k], tot)
                       for k in ("<16", "16-32", "32-64", "64-128", ">=128")})
    print("depth:", {k: pct(el["depth"][k], tot) for k in sorted(el["depth"])})
    print("median min(w,h):", int(np.median(el["minwh_all"])))
    stot = sum(el["state"].values())
    print("state(top):", el["state"].most_common(6), "of", stot)
    print("\nscreen tone:", {k: pct(v, sc['n']) for k, v in sc["tone"].items()})
    print("scale:", {k: pct(v, sc['n']) for k, v in sorted(sc["scale"].items())})
    print("script:", {k: pct(v, sc['n']) for k, v in sc["script"].items()})
    print("era:", {k: pct(v, sc['n']) for k, v in sc["era"].items()})
    print("nuisance:", {k: pct(v, sc['n']) for k, v in sc["nz"].items()})
    print("archetype top5:", sc["arche"].most_common(5))

    # corner collision rate (input to round-trip discussion)
    tlr = el["tl_collide"] / max(1, el["tl_cells"])
    brr = el["br_collide"] / max(1, el["br_cells"])
    print(f"\nstride-4 corner collisions: TL {tlr:.4%}, BR {brr:.4%} "
          f"(two same-type corners sharing one 4x4 cell)")

    # per-class min(w,h) quantiles -> LaTeX
    rows = []
    for c, vals in sorted(el["per_cls_minwh"].items(),
                          key=lambda kv: -len(kv[1])):
        v = np.array(vals)
        rows.append((c, len(v), int(np.percentile(v, 25)),
                     int(np.median(v)), int(np.percentile(v, 75)),
                     int(np.percentile(v, 95))))
    tex = ["\\begin{tabular}{lrrrrr}", "\\toprule",
           "class & n & p25 & median & p75 & p95 \\\\", "\\midrule"]
    for c, n, p25, med, p75, p95 in rows:
        tex.append(f"{c} & {n:,} & {p25} & {med} & {p75} & {p95} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (out / "per_class_size.tex").write_text("\n".join(tex))
    (out / "dist_summary.json").write_text(json.dumps(dict(
        element=dict(boundary=dict(el["boundary"]), sizebin=dict(el["sizebin"]),
                     depth={str(k): v for k, v in el["depth"].items()},
                     state=dict(el["state"]), n_el=el["n_el"],
                     median_minwh=int(np.median(el["minwh_all"])),
                     tl_collision=tlr, br_collision=brr),
        screen={k: dict(sc[k]) for k in ("tone", "era", "scale", "script", "nz")},
        screen_n=sc["n"], archetype=dict(sc["arche"])), indent=1, default=str))
    print(f"\nwrote {out}/per_class_size.tex and dist_summary.json")


if __name__ == "__main__":
    main()
