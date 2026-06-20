# Design notes - tiny-gui-detector

## 1. Premise: screenshots are not photographs

A GUI screenshot is renderer output, not sensor output. That changes
everything a detector should be:

- Boxes are **axis-aligned and pixel-exact**; a 1px miss is a real error.
  Eval should emphasize AP@0.9 and center-click accuracy, not AP@0.5.
- Edges are **crisp 1px luminance steps**, not texture gradients.
- Elements **nest** (button in card in panel in window) and tile in rows and
  columns. Classic NMS actively destroys correct output here.
- Fills are **flat**; interiors carry almost no information. The information
  lives at borders, corners, and "ink" (text/icons).
- Class identity is mostly determined by **content and context** (text,
  glyph, position), not silhouette.
- The "real" distribution is itself synthetic - every real screenshot was
  produced by a deterministic renderer from a structured description. So
  synthetic training data has **no physics gap**, only a distribution gap,
  which randomization + an eval feedback loop can close. Labels are free:
  the structured description *is* the ground truth.

Generic detectors (YOLO-style, DETR-style) pay parameters for invariances
GUIs don't have (scale/rotation/texture robustness) and fight properties GUIs
do have (NMS vs nesting). Exploiting the priors lets the network shrink by an
order of magnitude.

## 2. The tiny thesis

> The network only does **local pattern detection**. **Exact geometry**
> assembles boxes with zero parameters. A small **verifier** restores
> precision.

Corners, edges, and ink are local, scale-free evidence - a top-left corner
looks identical on a 20px checkbox and a 900px panel. So there is no extent
regression, no multi-scale detection head, no anchors, no matching. One
stride-4 output grid carries everything.

### Pipeline

```
image ──► tiny backbone (strip convs + global gate) ──► stride-4 maps:
            tl, br  corner heatmaps (+4 sub-cell offset channels)
            eh, ev  horizontal / vertical edge maps (drawn borders only)
            m       content mask (text + icon ink)
                                  │
        zero-parameter grouping (numpy):
            peak-pick corners → TL×BR pairing scored in O(1) per pair via
            integral images over eh/ev (≥3 of 4 sides above threshold)
            + connected components of m → borderless elements (labels, icons)
            + dedupe only near-identical (IoU>0.92; nesting survives)
            + parent = smallest containing box with IoA ≥ 0.9
                                  │
        ROI verifier (~79K params): 5×5 pooled feature crop + 6 geometry
        scalars → objectness + 13-way class. Prunes frankenboxes, names things.
```

### Verified parameter budget (from `make smoke`)

| Part | Params |
|---|---|
| Backbone (stem, S4×3, S8×4, S16×3, context, fusion) + heads | 109,529 |
| ROI verifier | 78,830 |
| Grouping / decode | 0 |
| **Total** | **188,359** (~12.7× smaller than YOLO26n's 2.4M) |

Strip blocks (1×k and k×1 depthwise convs summed with a 3×3) are the
convolutional stand-in for axial attention: borders are long thin structures,
and rows/columns are the natural propagation paths in GUIs - at ~2K params
per block. A pooled SE-style gate injects theme-level context (dark mode,
accent hue) for ~9K params.

## 3. The frankenbox problem (why the verifier exists)

Pairing the TL corner of card A with the BR corner of its aligned sibling
card B yields a candidate whose four sides all show strong edge evidence - 
top/bottom rows are shared by both cards, left is A's left, right is B's
right. **Geometry cannot reject it.** We deliberately do not try: interior-
crossing heuristics were considered and rejected because legitimate parents
contain children whose edges span nearly their full width (an input inside a
card covers ~0.95 of its width), so any such filter trades recall for
precision. The verifier sees the pooled feature map inside the candidate - a
frankenbox contains a full vertical border with padding on both sides, which
a real element never does - and learns the distinction cheaply.

Consequence for training: candidate mining (`verifier.mine_rois`) builds
positives from jittered GT boxes and negatives from explicit frankenboxes +
random off-element boxes. Hard-negative mining from the live grouper is a
good upgrade once stage 1 is converged.

## 4. Training recipe

- **Stage 1 (dense):** AdamW lr 2e-3, wd 1e-4, grad-clip 1.0. Penalty-reduced
  focal (α=2, β=4) on corner heatmaps; BCE with pos_weight on sparse eh/ev
  (12.0) and m (3.0); masked L1 on sub-cell offsets at exact corner cells.
  Every pixel of every screen carries supervision - that density is why ~110K
  params converge from scratch.
- **Stage 2 (verifier):** detector frozen; BCE objectness + CE class on
  positives.
- **Data:** infinite, generated on the fly inside the dataloader
  (`guidet/data.py`); no dataset on disk, no epoch, no repeats. Resolution/
  aspect (area-preserving, /16) and DPI scale are re-sampled per batch
  (`--fixed-res` disables); capture nuisances default on (`--no-nuisance`).
- **No** mosaic, mixup, EMA, flips, rotations, multi-scale resizing. DPI
  diversity comes from *re-rendering* at other scales (a generator knob),
  never from resampling images - resampling destroys the 1px edge statistics
  the model feeds on.

## 5. Evaluation plan (todo: `guidet/eval.py`)

- AP@{0.5, 0.75, **0.9**} - the 0.9 column is the one that matters.
- **Center-click accuracy**: predicted box center falls inside the GT box
  (the metric a UI-automation consumer actually feels).
- **Parent-tree F1** over recovered containment edges.
- Held-out generator seeds for synthetic eval; **~100–200 hand-checked real
  screenshots, eval-only**, as the distribution-gap meter. Where errors
  cluster → widen the generator there (the generator is a debuggable knob).

## 6. Data roadmap

1. **This repo:** PIL generator (`guidet/synth.py`) - 13 classes, coherent
   per-screen themes (light/dark/dim tones, multi-family font pool,
   Latin/Cyrillic/Greek/RTL locales, per-screen widget-state priors), five
   screen archetypes (dashboard / centered auth / settings / table page /
   sparse dialog), nested group containers and wells, list rows, data
   tables, charts whose gridlines are deliberate unlabeled hard negatives,
   a DPI `scale` re-render knob, and post-render capture nuisances (JPEG
   round-trips, photometric jitter) applied after GT is fixed. Throughput
   is FreeType-bound (~6 labeled screens/s/core on a throttled laptop).
2. **Real renderer:** Playwright + headless Chromium. Generate HTML
   (component templates × random props × randomized CSS variables) or load
   real pages; screenshot at deviceScaleFactor ∈ {1, 1.25, 1.5, 2}; extract
   GT by injected JS: `getBoundingClientRect()` (boxes),
   `getComputedStyle()` (border-width/fill → the `border` flag),
   `Range.getClientRects()` (text line boxes), DOM tree (parents). Filter
   invisible/zero-area/coincident-wrapper nodes via `elementFromPoint`
   sampling. Generated pages = clean labels; harvested real pages = realistic
   distribution with slight label noise; train on both.
3. **Native apps:** Android view hierarchies (Rico-style), desktop
   accessibility APIs (UIA / AT-SPI).

Nuisance randomization implemented: JPEG quantization (single and double
pass), photometric jitter, ellipsized overflow text, focus rings, error and
disabled states, RTL fonts (Arabic/Hebrew via raqm; CJK gated on installed
fonts), anti-aliased widget arcs (supersampled sprites - the canvas is never
resampled). Still worth adding as the eval set demands: cursor sprites,
tooltips, partially occluding windows (needs DROP + ignore-region loss
masking), scrollbars, window chrome.

## 7. Scaling up later (out of scope here)

If capacity ever becomes the bottleneck, the same priors transfer to a
DETR-style design: native-resolution input with an edge-aware stem (keep
stride 4), axial attention, set prediction without NMS, dense auxiliary
edge/corner supervision, and box refinement by **edge-snapping** - 1D
soft-argmax over predicted edge maps within ±8px of each regressed side.
The tiny model is the existence proof that the supervision and decode are
sound; the big one would just buy classification breadth and robustness to
exotic skins.
