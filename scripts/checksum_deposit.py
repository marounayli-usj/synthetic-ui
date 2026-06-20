#!/usr/bin/env python
"""Integrity / reproducibility checksums for the released tinydet deposit.

The full deposit is ~24 GB (300,000 files); a byte-level SHA-256 over every
file is too slow to recompute on demand and not the useful integrity artifact
for a reuser. This script instead produces two things the author can cite:

  1. AGGREGATE checksum (the primary artifact, fast, whole-deposit):
     a "manifest-of-manifests" SHA-256. We build a deterministic text blob
     consisting of
         - the raw bytes of manifest.json and data.yaml, then
         - one line "<relpath>\t<size_bytes>" for EVERY file in the deposit,
           sorted by relpath,
     and hash that blob. This pins the exact file inventory (every filename)
     and every file's size, plus the two top-level metadata files, in a single
     hash. Any added/removed/renamed/resized file changes it. It does NOT hash
     pixel/label *contents* (that is the stratified sample's job), so it is
     cheap to recompute (a directory walk + stat, no file reads).

  2. STRATIFIED SAMPLE of full-content SHA-256s: a fixed, seed-deterministic
     sample of files spanning {train,val} x {images,labels,gt}, each hashed
     over its full bytes. This lets a reuser verify that a handful of actual
     PNG/txt/json payloads are byte-identical, without rehashing 24 GB.

Output: out/deposit_checksums.json. Everything hashed is documented inline in
the JSON ("description" fields) so the numbers are self-explaining in a paper.

Usage:
    python scripts/checksum_deposit.py \
        [--root out/dataset100k] [--out out/deposit_checksums.json] \
        [--sample-n 200] [--seed 0]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import sys


def sha256_file(path: str, chunk: int = 1 << 20) -> tuple[str, int]:
    """Full-content SHA-256 of a file; returns (hexdigest, size_bytes)."""
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def walk_files(root: str) -> list[str]:
    """All regular files under root, as paths relative to root, sorted."""
    out = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            if os.path.isfile(full):
                out.append(os.path.relpath(full, root))
    out.sort()
    return out


def aggregate_checksum(root: str, rel_files: list[str]) -> dict:
    """Manifest-of-manifests: hash manifest.json + data.yaml + sorted
    (relpath, size) inventory of the whole deposit. Pins the file set and
    every file's size without reading pixel/label contents.
    """
    h = hashlib.sha256()
    blob_parts: list[bytes] = []

    for meta in ("manifest.json", "data.yaml"):
        p = os.path.join(root, meta)
        if os.path.exists(p):
            with open(p, "rb") as f:
                data = f.read()
            blob_parts.append(b"META\t" + meta.encode() + b"\t" + data + b"\n")

    total_bytes = 0
    for rel in rel_files:  # already sorted
        size = os.path.getsize(os.path.join(root, rel))
        total_bytes += size
        blob_parts.append(rel.encode() + b"\t" + str(size).encode() + b"\n")

    for part in blob_parts:
        h.update(part)

    return {
        "algorithm": "sha256",
        "value": h.hexdigest(),
        "n_files_inventoried": len(rel_files),
        "total_bytes_inventoried": total_bytes,
        "description": (
            "SHA-256 over a deterministic blob = raw bytes of manifest.json "
            "and data.yaml, followed by one '<relpath>\\t<size_bytes>' line "
            "for every file in the deposit, sorted by relpath. Pins the "
            "complete file inventory (every filename) and each file's size, "
            "plus both metadata files, in one hash. Recomputable in seconds "
            "(stat only, no payload reads). Detects any added, removed, "
            "renamed, or resized file."
        ),
    }


def stratified_sample(root: str, rel_files: list[str], n: int, seed: int) -> dict:
    """Fixed seed-deterministic sample across {train,val} x {images,labels,gt},
    each hashed over full bytes.
    """
    strata: dict[str, list[str]] = {}
    for rel in rel_files:
        parts = rel.split(os.sep)
        if len(parts) >= 2 and parts[0] in ("images", "labels", "gt") and parts[1] in ("train", "val"):
            key = f"{parts[0]}/{parts[1]}"
            strata.setdefault(key, []).append(rel)

    keys = sorted(strata)
    per = max(1, n // max(1, len(keys))) if keys else 0

    rng = random.Random(seed)
    sampled: list[dict] = []
    for key in keys:
        files = sorted(strata[key])
        take = min(per, len(files))
        for rel in rng.sample(files, take):
            digest, size = sha256_file(os.path.join(root, rel))
            sampled.append({"path": rel, "sha256": digest, "bytes": size})

    sampled.sort(key=lambda d: d["path"])
    return {
        "algorithm": "sha256",
        "seed": seed,
        "requested_n": n,
        "actual_n": len(sampled),
        "strata": keys,
        "per_stratum": per,
        "description": (
            "Full-content SHA-256 of a fixed, seed-deterministic sample of "
            "files, balanced across {images,labels,gt} x {train,val}. Lets a "
            "reuser confirm that real PNG/txt/json payloads are byte-identical "
            "without rehashing the whole 24 GB archive. Re-run with the same "
            "--seed/--sample-n to reproduce exactly these files and digests."
        ),
        "files": sampled,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="out/dataset100k")
    ap.add_argument("--out", default="out/deposit_checksums.json")
    ap.add_argument("--sample-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(f"ERROR: deposit root not found: {root}", file=sys.stderr)
        return 1

    print(f"[checksum] walking {root} ...", file=sys.stderr)
    rel_files = walk_files(root)
    print(f"[checksum] {len(rel_files)} files inventoried", file=sys.stderr)

    print("[checksum] computing aggregate manifest-of-manifests ...", file=sys.stderr)
    agg = aggregate_checksum(root, rel_files)

    print(f"[checksum] hashing stratified sample (n~{args.sample_n}) ...", file=sys.stderr)
    sample = stratified_sample(root, rel_files, args.sample_n, args.seed)

    result = {
        "deposit_root": root,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_files_total": len(rel_files),
        "aggregate_checksum": agg,
        "stratified_sample": sample,
        "what_is_hashed": (
            "aggregate_checksum pins the whole-deposit file inventory + sizes "
            "+ metadata files in one fast, citable SHA-256; stratified_sample "
            "gives full-content SHA-256s for a fixed balanced subset so a "
            "reuser can spot-verify payload bytes cheaply."
        ),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[checksum] aggregate sha256 = {agg['value']}", file=sys.stderr)
    print(f"[checksum] wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
