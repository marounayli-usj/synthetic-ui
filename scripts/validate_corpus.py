"""Validate corpus JSON files against guidet/corpus/SCHEMA.md.

  python scripts/validate_corpus.py guidet/corpus/*.json
Exit code 0 = all valid; prints per-file violations otherwise.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SLOTS = {"name", "org", "product", "project", "num", "date", "email"}
TRADEMARKS = re.compile(
    r"\b(google|slack|jira|github|gitlab|microsoft|apple|amazon|netflix|"
    r"spotify|facebook|meta|twitter|figma|notion|trello|asana|zoom|dropbox|"
    r"salesforce|adobe|oracle|chatgpt|openai)\b", re.I)
MIN_EN = dict(headings=40, body=120, buttons=40, settings_rows=30,
              table_headers=24, cell_values=40, chat=60, notifications=40,
              errors_empty=24, placeholders=16)
MIN_ENT = dict(person=24, org=12, product=16, project=12)
SENT_CATS = ("body", "notifications")


def check(path: Path) -> list[str]:
    errs = []
    doc = json.loads(path.read_text())
    lang = doc.get("lang", "en")
    half = lang != "en"
    for k, n in MIN_ENT.items():
        vals = doc.get("entities", {}).get(k, [])
        if len(vals) < (n // 2 if half else n):
            errs.append(f"entities.{k}: {len(vals)} < min")
    for cat, n in MIN_EN.items():
        vals = doc.get("strings", {}).get(cat, [])
        need = n // 2 if half else n
        if len(vals) < need:
            errs.append(f"strings.{cat}: {len(vals)} < {need}")
        if len(set(vals)) != len(vals):
            errs.append(f"strings.{cat}: exact duplicates")
        starts = [" ".join(v.split()[:3]).lower() for v in vals]
        if vals and len(set(starts)) < len(vals) * .85:
            errs.append(f"strings.{cat}: >15% near-duplicate openings")
        for v in vals:
            if len(v) > 90:
                errs.append(f"strings.{cat}: too long: {v[:40]}...")
            for slot in re.findall(r"\{(\w+)\}", v):
                if slot not in SLOTS:
                    errs.append(f"strings.{cat}: bad slot {{{slot}}} in: {v}")
            if TRADEMARKS.search(v):
                errs.append(f"strings.{cat}: trademark in: {v}")
            if cat in SENT_CATS and v and v[-1] not in ".!?":
                errs.append(f"strings.{cat}: no terminal punctuation: {v}")
    return errs


def main() -> int:
    bad = 0
    files = [Path(p) for p in sys.argv[1:]] or sorted(
        Path("guidet/corpus").glob("*.json"))
    for p in files:
        errs = check(p)
        status = "OK" if not errs else f"{len(errs)} VIOLATIONS"
        print(f"{p.name}: {status}")
        for e in errs[:20]:
            print(f"   - {e}")
        bad += bool(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
