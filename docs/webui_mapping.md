# WebUI role → class mapping (transfer experiment, Table 7)

The transfer experiment evaluates detectors on the **WebUI** validation split
through our shared evaluator (`guidet/eval.py`). WebUI ships, per DOM element,
an **ARIA role** (or DOM tag for roleless nodes) and boxes at the four CSS
box-model levels (content / padding / border / margin).
`scripts/convert_webui.py` maps each element's role onto our **13 classes** and
derives honest per-side border supervision from the box geometry. This document
records the complete mapping, the per-class element counts produced on the
811-page validation split, the roles that are excluded, and how nested /
invisible DOM nodes are handled.

All counts below are computed from the **converted data on disk**
(`out/webui/gt/val/*.json`, the same sidecars the evaluator reads) and from a
replay of the converter's role accounting over the raw val parquet
(`out/webui_raw/val`). They are not recalled from memory.

## 1. The 13 target classes

`navbar, panel, button, input, dropdown, checkbox, radio, toggle, slider,
progress, label, icon, image` - identical to the synthetic generator's
`CLASSES`, so a single class list is shared by the synthetic data, the WebUI
conversion, and the evaluator.

## 2. Role → class mapping table (`ARIA_MAP` in `scripts/convert_webui.py`)

Each row is the literal `ARIA_MAP` entry. Roles not listed here map to `None`
and are **excluded** (see §5). When an element carries several roles,
`best_role()` picks the most actionable one (a `link` beats the generic
`StaticText` it co-occurs with): widget roles first, then container
(navbar/panel), then label, else the first role.

| our class | ARIA roles / DOM tags mapped to it |
|---|---|
| **button**   | `button`, `link`, `tab`, `menuitem`, `option`, `treeitem`, `disclosuretriangle` |
| **input**    | `textbox`, `searchbox`, `spinbutton` |
| **dropdown** | `combobox`, `listbox`, `menu` |
| **checkbox** | `checkbox`, `menuitemcheckbox` |
| **radio**    | `radio`, `menuitemradio` |
| **toggle**   | `switch` |
| **slider**   | `slider`, `scrollbar` |
| **progress** | `progressbar` |
| **navbar**   | `navigation`, `banner`, `menubar`, `toolbar`, `contentinfo` |
| **panel**    | `dialog`, `alertdialog`, `region`, `article`, `complementary`, `form`, `main`, `tabpanel`, `group`, `search` |
| **label**    | `StaticText`, `paragraph`, `heading`, `LabelText`, `label`, `listitem`, `term`, `definition`, `caption`, `code`, `time`, `blockquote`, `cell`, `columnheader`, `rowheader`, `gridcell`, `DescriptionListTerm`, `DescriptionListDetail`, `mark`, `strong`, `emphasis`, `superscript`, `subscript` |
| **image**    | `image`, `img`, `canvas`, `SvgRoot`, `figure`, `EmbeddedObject`, `video`, `graphics-document` |
| **icon**     | `graphics-symbol`; **plus** any `image`-mapped role whose box has `max(w,h) ≤ 40 px` is **re-routed to `icon`** (`role_to_cls`) |

### Size-conditioned override
`role_to_cls(role, w, h)` applies one geometric override: a role that maps to
`image` is emitted as **`icon`** when `max(w, h) ≤ 40 px`. This is the only
mapping decision that depends on geometry rather than role alone, and it is why
`img` appears under both `image` and `icon` in the per-role tally.

## 3. Per-class element counts on the 811-page val split

From `out/webui/gt/val` (the released conversion the evaluator scores):
**811 images, 20,810 elements total.**

| class | count | share |
|---|---:|---:|
| label    | 11,114 | 53.4% |
| button   |  7,734 | 37.2% |
| image    |  1,275 |  6.1% |
| icon     |    395 |  1.9% |
| input    |    173 |  0.8% |
| checkbox |     63 |  0.3% |
| navbar   |     19 |  0.1% |
| radio    |     18 |  0.1% |
| dropdown |      9 | <0.1% |
| panel    |      8 | <0.1% |
| slider   |      1 | <0.1% |
| progress |      1 | <0.1% |
| **toggle** | **0** | 0% |

**Class imbalance is severe and is the headline reason the evaluation reports
class-agnostic AP.** Two classes (label + button) are 90.6% of all boxes; the
`switch`→`toggle` role never survives into val (0 instances), and
`slider`/`progress` have a single instance each. With role-mapping noise on top,
per-class mAP is dominated by a handful of classes, so **class-agnostic AP is the
robust transfer headline** and class-aware mAP is reported only as a secondary
diagnostic.

### Boundary-group composition (drives the AP geometry, not class)
The converter derives `border` / per-side `sides` honestly from
border-vs-padding box geometry (`boxes_to_border`): a side is "drawn" only where
the border box extends ≥1 px past the padding box.

| group | count | share |
|---|---:|---:|
| borderless    | 19,672 | 94.5% |
| bordered      |    625 |  3.0% |
| partial-sided |    513 |  2.5% |

WebUI val is overwhelmingly **borderless text** (labels + link text), which is
exactly where both detectors transfer worst - consistent with the manuscript's
finding that the synthetic→real gap concentrates in borderless text recall.

## 4. Per-role mapping tally (raw val parquet, geometry-filtered)

Replaying the converter's role accounting over `out/webui_raw/val` at 1280×720
(before the per-page `len(els) < 4` drop, so totals are marginally above the
final GT counts in §3):

| raw role | → class | count |
|---|---|---:|
| StaticText      | label    | 11,189 |
| link            | button   |  7,417 |
| img             | image    |  1,311 |
| img             | icon     |    394 |
| button          | button   |    325 |
| textbox         | input    |     99 |
| searchbox       | input    |     72 |
| checkbox        | checkbox |     63 |
| listitem        | label    |     27 |
| radio           | radio    |     18 |
| banner          | navbar   |     15 |
| paragraph       | label    |     11 |
| gridcell        | label    |     10 |
| menuitem        | button   |     10 |
| combobox        | dropdown |      9 |
| treeitem        | button   |      8 |
| heading         | label    |      5 |
| complementary   | panel    |      4 |
| tab             | button   |      4 |
| dialog          | panel    |      3 |
| contentinfo     | navbar   |      3 |
| figure          | image    |      3 |
| region          | panel    |      2 |
| spinbutton      | input    |      2 |
| graphics-symbol | icon     |      2 |
| option          | button   |      1 |
| slider          | slider   |      1 |
| navigation      | navbar   |      1 |
| progressbar     | progress |      1 |

The mapping is dominated by `StaticText→label` and `link→button` (89% of all
mapped boxes). `link→button` is the single largest source of **role-mapping
noise**: WebUI `link`s are textual hyperlinks, which a human annotator might
label `label` rather than `button`; this is a known limitation and the second
reason class-agnostic AP is the headline.

## 5. Excluded / ambiguous roles

A role absent from `ARIA_MAP` maps to `None` and the element is **dropped**
(`role_to_cls` returns `None` → `skipped_roles[role] += 1`, no GT emitted).
Skipped roles over the val parquet (geometry-filtered):

| skipped role | count | reason |
|---|---:|---|
| generic                 | 564 | roleless DOM wrapper - no semantic class; would be an arbitrary container box |
| Iframe                  |  99 | embedded document; its own DOM is not part of this page's labels |
| LineBreak               |  14 | zero-content layout artifact |
| LayoutTableCell         |  12 | presentational table cell (no semantic `cell`/`gridcell` role) |
| ListMarker              |  10 | bullet/number glyph, not a labeled UI element |
| Canvas                  |   9 | (only when it appears as a *role*; the `canvas` **tag** maps to `image`) |
| separator               |   8 | hairline divider - deliberately unlabeled (matches our hard-negative convention) |
| FooterAsNonLandmark     |   7 | non-landmark footer wrapper |
| IframePresentational    |   6 | presentational iframe |
| Section                 |   4 | generic sectioning wrapper |

**Total skipped on val: 733 elements** across these 10 roles. These are
excluded by design: they are either non-visual layout wrappers (`generic`,
`Section`, `FooterAsNonLandmark`, `LineBreak`, `ListMarker`), embedded
sub-documents whose internals are not this page's GT (`Iframe*`), or
deliberately-unlabeled dividers (`separator`) that match our hard-negative
convention. None corresponds to one of our 13 visual element classes, so
mapping them would fabricate boxes the evaluator cannot fairly score.

**Ambiguous roles handled by precedence, not exclusion:** elements with multiple
roles (e.g. a `link` that is also `StaticText`) are resolved by `best_role()`'s
fixed precedence (widget > container > label > first), so they are mapped, not
dropped.

## 6. Nested and invisible DOM nodes

- **Nesting is preserved, not collapsed.** Every qualifying element (its own
  ARIA role + border box) becomes its own GT box; a button inside a navbar
  inside a page all coexist. This matches our "nesting is signal" invariant - 
  the evaluator never applies NMS, and parent edges are *derived* from box
  containment by the same rule for every model (`assign_parents`), not read from
  a stored DOM tree.
- **Box source.** The **border box** is used as the element box (the visible
  outer edge); per-side border supervision comes from comparing the border box
  to the **padding box** (a side is drawn where border extends ≥1 px past
  padding). Ink/content boxes (the **content box**) are recorded separately for
  text-bearing classes (`label, button, icon, input`) to supervise the content
  mask.
- **Geometric / visibility filters (drop, do not relabel).** An element is
  dropped before any GT is written if:
  - its border box is missing or has < 4 coordinates;
  - `w < 4 px`, `h < 4 px`, or `w·h < min_area` (default 80 px²) - sub-pixel and
    hairline nodes;
  - it is fully off-canvas (`x1 ≤ 0`, `y1 ≤ 0`, `x0 ≥ W`, or `y0 ≥ H`);
  - after clamping to the image, the clamped box is < 4 px on a side.
  These remove zero-area / invisible / off-screen DOM nodes that carry a role
  but no visible pixels. (WebUI itself pre-filters most CSS-hidden nodes via
  `elementFromPoint` sampling at capture time; the above are the converter's
  additional geometric guards.)
- **Resolution gate.** Only pages rendered at exactly **1280×720** are kept
  (`--tw 1280 --th 720`); other resolutions are skipped so the eval set is a
  single clean desktop resolution. (See the resolution caveat: synthetic is
  rendered at 1280×800, WebUI is evaluated at 1280×720.)
- **Per-page minimum.** Pages with fewer than 4 qualifying elements are dropped
  entirely (degenerate / near-empty captures). This is why the per-role tally in
  §4 (884 pages passing geometry) slightly exceeds the §3 final counts (811
  pages with ≥4 elements).

## 7. Reproduce

```sh
# per-class val counts (from converted GT on disk)
RLPY -c "import json,glob;from collections import Counter;\
c=Counter();[c.update(e['cls'] for e in json.load(open(p))['el']) \
for p in glob.glob('out/webui/gt/val/*.json')];print(c)"

# per-role mapping + skipped-role tally (replay over raw parquet)
# see the inline replay in this revision's bootstrap/mapping task, or
RLPY scripts/convert_webui.py --src out/webui_raw/val --split val --out /tmp/webui_check
# prints "top classes", "top SKIPPED roles", "resolutions seen"
```
