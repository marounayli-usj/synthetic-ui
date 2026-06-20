"""Stratified sampler for the *human* GT audit (the non-pixel-measurable
properties).

The independent pixel audit (``scripts/independent_audit.py``) can only check
properties that are visible in the rendered pixels: boundary visibility, edge
localisation, and box-vs-ink tightness. It **cannot** verify two properties that
require human judgement against the screen:

  * **class assignment** -- is the label ``button`` / ``input`` / ``label`` /
    ... the *correct* semantic class for that widget?
  * **parenthood** -- is the stored parent the correct containing element under
    the dataset's containment convention?

This script draws a **stratified** sample of GT elements (balanced across class,
archetype and boundary type) and emits a blinded annotation template -- one row
per sampled element -- plus a per-element crop reference (the screen PNG path and
the element box, so an annotator can view the element in context). The human
pass itself is **TODO(author)**: this script fabricates no judgement, only the
worksheet. See ``docs/human_audit_protocol.md`` for the blinded protocol.

Outputs (under ``out/audit/human/`` by default):
  * ``human_audit_template.csv``  -- the worksheet a blinded annotator fills.
  * ``human_audit_template.json`` -- same rows, machine-readable, with the
    held-out answer key under a separate ``_key`` block the annotator never sees
    (the template CSV does NOT contain the released class/parent).

Run
---
    python scripts/human_audit_sample.py --n 300
    python scripts/human_audit_sample.py --n 300 --per-class-cap 40 --seed 7
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import defaultdict


def load_sidecars(gt_dir):
    files = sorted(f for f in os.listdir(gt_dir) if f.endswith(".json"))
    for fn in files:
        with open(os.path.join(gt_dir, fn)) as f:
            yield json.load(f)


def boundary_type(e):
    if e.get("border"):
        return "full"
    if e.get("sides"):
        return "partial"
    return "borderless"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/dataset100k")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=300,
                    help="target number of elements to sample")
    ap.add_argument("--per-class-cap", type=int, default=40,
                    help="max sampled elements per (class) to keep balance")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/audit/human")
    args = ap.parse_args()

    gt_dir = os.path.join(args.data, "gt_v2", args.split)
    img_rel = os.path.join("images", args.split)
    if not os.path.isdir(gt_dir):
        raise SystemExit(f"no gt_v2 dir: {gt_dir}")
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    # Gather a pool of candidate elements, tagged with their strata.
    pool = []
    id_to_box = {}            # (seed, id) -> box, for parent lookup
    parent_of = {}            # (seed, id) -> parent id
    cls_of = {}               # (seed, id) -> cls
    for sc in load_sidecars(gt_dir):
        seed = sc["seed"]
        prov = sc.get("provenance") or {}
        for e in sc["el"]:
            key = (seed, e["id"])
            id_to_box[key] = e["box"]
            parent_of[key] = e.get("parent")
            cls_of[key] = e["cls"]
        for e in sc["el"]:
            pool.append(dict(
                seed=seed,
                el_id=e["id"],
                cls=e["cls"],
                source_role=e.get("source_role", e["cls"]),
                btype=boundary_type(e),
                archetype=prov.get("archetype", "?"),
                theme=prov.get("theme_tone", "?"),
                scale=prov.get("display_scale", sc.get("scale")),
                box=e["box"],
                parent=e.get("parent"),
                meta=e.get("meta") or {},
            ))

    if not pool:
        raise SystemExit("empty element pool")

    # Stratified draw: round-robin over (class, boundary_type) buckets, capped
    # per class, until we reach n. This balances the rare classes up and the
    # common 'label' class down so the human pass covers the taxonomy, not just
    # the modal class.
    buckets = defaultdict(list)
    for r in pool:
        buckets[(r["cls"], r["btype"])].append(r)
    for k in buckets:
        rng.shuffle(buckets[k])

    keys = sorted(buckets.keys())
    rng.shuffle(keys)
    per_class = defaultdict(int)
    chosen = []
    progressing = True
    while len(chosen) < args.n and progressing:
        progressing = False
        for k in keys:
            if len(chosen) >= args.n:
                break
            cls = k[0]
            if per_class[cls] >= args.per_class_cap:
                continue
            if buckets[k]:
                chosen.append(buckets[k].pop())
                per_class[cls] += 1
                progressing = True

    # Build the worksheet rows. The annotator-visible CSV deliberately OMITS the
    # released class and parent (blinding); the JSON keeps them in a `_key`
    # block for post-hoc scoring by the author, never shown to the annotator.
    template_rows = []
    key_rows = []
    for i, r in enumerate(chosen):
        seed = r["seed"]
        img_path = os.path.join(img_rel, "%08d.png" % seed)
        parent_key = (seed, r["parent"]) if r["parent"] is not None else None
        parent_box = id_to_box.get(parent_key) if parent_key else None
        parent_cls = cls_of.get(parent_key) if parent_key else None
        sample_id = f"S{i:04d}"
        # annotator-visible fields (blinded: NO released class/parent shown)
        template_rows.append({
            "sample_id": sample_id,
            "image_path": img_path,
            "seed": seed,
            "el_id": r["el_id"],
            "box_x0y0x1y1": json.dumps(r["box"]),
            "parent_box_x0y0x1y1": json.dumps(parent_box) if parent_box else "",
            "drawn_text": (r["meta"].get("text") or "")[:60],
            # --- fields the annotator FILLS (left blank) ---
            "class_correct__y_n_unsure": "",
            "best_class_if_no": "",
            "parent_correct__y_n_unsure": "",
            "correct_parent_box_if_no": "",
            "notes": "",
        })
        # hidden answer key (author-only)
        key_rows.append({
            "sample_id": sample_id,
            "seed": seed,
            "el_id": r["el_id"],
            "released_cls": r["cls"],
            "source_role": r["source_role"],
            "released_parent_id": r["parent"],
            "released_parent_cls": parent_cls,
            "btype": r["btype"],
            "archetype": r["archetype"],
            "theme": r["theme"],
            "scale": r["scale"],
        })

    csv_path = os.path.join(args.out, "human_audit_template.csv")
    cols = list(template_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(template_rows)

    json_path = os.path.join(args.out, "human_audit_template.json")
    with open(json_path, "w") as f:
        json.dump({
            "TODO": "TODO(author): a blinded human annotator must fill "
                    "human_audit_template.csv. No human result is included here.",
            "protocol": "docs/human_audit_protocol.md",
            "n_sampled": len(template_rows),
            "data": args.data, "split": args.split, "seed": args.seed,
            "strata_covered": _coverage(key_rows),
            "template": template_rows,
            "_key": key_rows,   # author-only answer key; NOT shown to annotator
        }, f, indent=2)

    print(f"sampled {len(template_rows)} elements "
          f"(target {args.n}, per-class cap {args.per_class_cap})")
    print("class coverage:", _coverage(key_rows)["by_class"])
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print("HUMAN PASS: TODO(author) -- see docs/human_audit_protocol.md")


def _coverage(key_rows):
    by_class = defaultdict(int)
    by_btype = defaultdict(int)
    by_arch = defaultdict(int)
    for r in key_rows:
        by_class[r["released_cls"]] += 1
        by_btype[r["btype"]] += 1
        by_arch[r["archetype"]] += 1
    return {"by_class": dict(sorted(by_class.items())),
            "by_boundary_type": dict(sorted(by_btype.items())),
            "by_archetype": dict(sorted(by_arch.items()))}


if __name__ == "__main__":
    main()
