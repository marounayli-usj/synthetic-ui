# tinydet

A synthetic dataset of desktop graphical user interface (GUI) screenshots with
render-time element annotations, and the open generator that produces it.

A GUI screenshot is the output of a deterministic renderer, not a camera, so the
program that draws an interface can record the position and identity of every
element as it paints it. The annotations are emitted by the renderer itself, which
removes the post-hoc labelling step and the box-pixel misalignment it introduces.
Every screen is a deterministic function of an integer seed.

This repository accompanies the Scientific Data Data Descriptor that describes
this dataset.

- Released dataset (Zenodo): https://doi.org/10.5281/zenodo.20705505
- Data: CC BY 4.0. Code: Apache-2.0. See `LICENSE`.

![synthetic screens](assets/synthetic_screens.png)
![labels demo](assets/labels_demo.png)

## What is in the release

- 100,000 images at 1280x800 pixels: 90,000 train (seeds 0-89,999) and 10,000
  validation (seeds 1,000,000-1,009,999).
- 6,547,952 annotated elements in 13 classes across 28 desktop interface
  archetypes.
- For each screen: a PNG image, a normalized detection label file
  (`class cx cy w h`), and a full-fidelity JSON sidecar (schema version 2) with
  per-element `id, cls, box, parent, border, sides, source_role, meta` and a
  screen-level `provenance` block. The versioned JSON Schema and validator are in
  `guidet/sidecar_schema.py` and `scripts/validate_sidecar.py`.

## Install

```
make setup          # numpy, pillow, torch, pytest (see requirements.txt)
make test           # the pytest suite
```

The generator requires a real TrueType font on the host and fails loudly if none
is found; it never falls back to a bitmap font.

## Reproduce the dataset

```
python scripts/gen_dataset.py --out out/dataset100k --n 90000 --n-val 10000 --procs $(nproc)
```

Each screen is reproduced from its seed and the pinned environment. To check that
re-rendering is byte-identical to a deposited build:

```
python scripts/verify_pixel_identity.py --data out/dataset100k --n 200
```

## Validate

The validation scripts used in the Data Descriptor are released here:

- `scripts/validate_sidecar.py`        sidecars against the versioned schema
- `scripts/independent_audit.py`       independent pixel audit of the annotations
                                       (imports nothing from the generator)
- `scripts/audit_misalignment_diag.py` boundary-localization forensic diagnostic
- `scripts/seed_allocation.py`         named seed blocks and disjointness check
- `scripts/near_dup.py`                train/validation near-duplication
- `scripts/dist_tables.py`             distribution tables from the stored fields
- `scripts/checksum_deposit.py`        deposit integrity checksums

## Baseline detector

The repository also contains the small prior-exploiting detector used as a
baseline in the Data Descriptor: a strip-convolution backbone with dense corner,
edge, and ink heads, a non-learned geometric decoder (`guidet/grouping.py`, numpy
only), and a small ROI verifier. One shared evaluator scores every model
(AP at IoU 0.5/0.75/0.9, centre-click accuracy, containment-tree F1).

```
python -m guidet.train --data-dir out/dataset100k --stage dense --out runs/dense.pt
python -m guidet.eval  --data out/dataset100k --split val --ckpt runs/dense.pt
```

## Layout

- `guidet/`  the package: `synth.py` (generator), `labels.py` (rasterizer),
  `grouping.py` (non-learned decoder), `model.py`, `verifier.py`, `losses.py`,
  `data.py`, `train.py`, `infer.py`, `eval.py`, `viz.py`, `corpus.py`,
  `phrases.py`, `sidecar_schema.py`, and `corpus/` (the validated text corpus).
- `scripts/`  dataset generation, validation, evaluation, and the transfer harness.
- `tests/`    the pytest suite.
- `docs/`     design and validation notes (`DESIGN.md`,
  `human_audit_protocol.md`, `webui_mapping.md`).

## Citation

Ayli, M. A synthetic dataset of desktop GUI screenshots with render-time element
annotations (release sdata-v1). Zenodo (2026).
https://doi.org/10.5281/zenodo.20705505
