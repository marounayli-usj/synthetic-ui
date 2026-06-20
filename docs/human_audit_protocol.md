# Human GT audit - blinded protocol (non-pixel-measurable properties)

> Status: **scaffold only.** This document and `scripts/human_audit_sample.py`
> produce the worksheet. The annotation pass itself is **TODO(author)** - no
> human judgement has been recorded yet, and none is fabricated anywhere in the
> repository.

## Why a *human* audit

The independent pixel audit (`scripts/independent_audit.py`) re-measures every
property that is decidable from the rendered pixels alone:

* boundary visibility (per side, length-weighted, corner-aware),
* edge localisation (boundary sits on the claimed coordinate),
* borderless box-vs-ink tightness.

Two ground-truth properties are **not** decidable from pixels and require human
judgement against the rendered screen:

1. **Class assignment** - is the released class (`button` / `input` / `label` /
   `icon` / `panel` / `navbar` / `checkbox` / `radio` / `toggle` / `slider` /
   `dropdown` / `progress` / `image`) the *correct* semantic label for that
   widget, as a human reading the screen would name it?
2. **Parenthood** - is the stored `parent` the correct containing element under
   the dataset's containment convention (the smallest element that visually
   contains this one)?

These are the two properties the paper must NOT claim to have pixel-audited.
This protocol scopes a small, blinded, reproducible human pass to estimate
their error rates.

## Sampling

`scripts/human_audit_sample.py` draws a **stratified** sample, balanced by
(class × boundary type) with a per-class cap, so rare classes (radio, slider,
progress, dropdown) are covered rather than drowned by the modal `label`/`button`
classes. Default N = 300; archetype/theme/scale are recorded per sample for
post-hoc slicing.

```
python scripts/human_audit_sample.py --n 300 --per-class-cap 40 --seed 0
```

Outputs (under `out/audit/human/`):

* `human_audit_template.csv` - the annotator worksheet. It is **blinded**: it
  shows the element box and (for the parenthood question) the released parent's
  box, the screen crop reference, and the drawn text, but **not** the released
  class or the released parent id. The annotator therefore judges from the
  pixels, not from the label under test.
* `human_audit_template.json` - same rows plus an author-only `_key` block
  holding the released class/parent (the answer key for scoring). The annotator
  is never shown `_key`.

## Blinding rules (must hold for the estimate to be unbiased)

1. The annotator sees the screen image and the element box (drawn as an overlay
   - see "Viewing" below), **never** the released class string or parent id.
2. For the class question the annotator picks the best class from the fixed
   13-way taxonomy *before* seeing the released label.
3. For the parent question the annotator is shown the candidate parent's box
   and answers whether that containment is correct; if "no", they mark the box
   of the element they consider the true parent.
4. At least two annotators label an overlapping subset (≥ 20%) so
   inter-annotator agreement (Cohen's κ) can be reported alongside the error
   rate. Disagreements are adjudicated by a third pass; adjudicated labels are
   the ones scored.
5. Scoring (`released == human`?) is done by the author *after* all worksheets
   are filled, by joining on `sample_id` against the `_key` block. "unsure"
   responses are reported separately, never silently counted as pass or fail.

## Viewing an element in context

Each row gives `image_path`, `box_x0y0x1y1`, and (for parenthood)
`parent_box_x0y0x1y1`. A minimal viewer: open the PNG, draw the element box in
one colour and the candidate-parent box in another, and zoom. (A ready overlay
helper can reuse `guidet/viz.py`; it is not required for the protocol and is
intentionally not imported by the sampler, which stays dependency-light.)

## Worksheet columns the annotator fills

| column | meaning |
|---|---|
| `class_correct__y_n_unsure` | is the element's class correct? `y` / `n` / `unsure` |
| `best_class_if_no` | if `n`, the correct class from the 13-way taxonomy |
| `parent_correct__y_n_unsure` | is the shown parent box the correct container? `y` / `n` / `unsure` |
| `correct_parent_box_if_no` | if `n`, the box `[x0,y0,x1,y1]` of the true parent (or `root`) |
| `notes` | free text (ambiguity, occlusion, multi-class widgets, …) |

## Reporting (TODO author, after the pass)

* class-correct rate and parent-correct rate, overall and per class /
  boundary type / archetype;
* "unsure" rate (a measure of intrinsic ambiguity, not error);
* inter-annotator κ on the overlap subset;
* a short error taxonomy of the confirmed mistakes (e.g. button-vs-label on
  text-only links, panel-vs-navbar on chrome strips, parent off-by-one in deep
  nests), feeding back into the generator as the pixel audit's residuals do.

**No human numbers are reported until this pass is run. Do not cite a human
class/parent accuracy from this scaffold.**
