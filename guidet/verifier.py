"""Stage 2: the ROI verifier.

Geometry over-generates candidates (including "frankenboxes" assembled from
the TL corner of one element and the BR of another - aligned siblings make
these geometrically indistinguishable). The verifier looks at the actual
feature map inside each candidate and prunes them, plus assigns a class.

``VerifierV2`` (current, design_model.md §3): per ROI a 7x7 pooled crop of
cat(fused features, all 6 sigmoided logit maps) - pooling the maps is free
feature compute and hands the verifier the eh/ev evidence directly - through
a small conv trunk (1x1 reduce -> 3x3 -> 3x3 s2). The 3x3 convs are
translation-tolerant interior-border detectors: a frankenbox contains a full
vertical border with padding on both sides, which a real element never does;
the old flatten-MLP had to memorize that signature position-by-position.

``ROIVerifier`` (legacy flatten-MLP over a 5x5 feature crop) is kept
importable for reference; checkpoints predating the bex/mx head change are
incompatible with the current detector anyway (clean break).

Iteration 5 (two-stage-detector move): the obj head doubles as a QUALITY
estimator. With ``objective="iou"`` the training target is the candidate's
best IoU against GT (floored to 0.0 below ``IOU_FLOOR``), loss = BCE with
soft targets, and a 4-delta refinement head (tanh-bounded to
``+-REFINE_BOUND`` in units of ROI extent) regresses the candidate toward
its matched GT box. The TARGET SCALE is cross-source comparable by
construction (one regressor, one GT-IoU scale for every candidate source),
so detect() ranks by sigmoid(obj) directly for such checkpoints; isotonic
calibration stays for legacy binary checkpoints (those load with the
refinement head untouched and behave exactly as before). Two caveats the
scale argument does NOT cover:

* Comparability in practice is only as good as per-source training
  coverage - source priors re-enter through sampling. Hence
  ``label_decode_rois`` keeps the [neg_iou, pos_iou) live band as soft
  targets under ``keep_band=True`` and subsamples positives at random over
  ALL qualifying candidates, never the decode-score-order prefix (which
  starved score-capped proposal sources). Before claiming the iou objective
  supersedes calibration, publish a per-source predicted-IoU-vs-true-IoU
  reliability plot from the trained checkpoint.
* Ranking by E[IoU] is the uniform-threshold-average statistic (integral of
  P(IoU>=t) dt): principled for the AP@{.5,.75,.9} average, NOT optimal for
  mAP50 alone, which wants P(IoU>=.5) - the two diverge under
  source-conditional variance (high-variance band/cell proposals vs
  reliably-snapped blobs). If a trained run shows mAP50 lagging while
  mAP75/90 improve, the remedy is a 2-logit head (E[IoU] + P(IoU>=.5)) or a
  monotone blend - not abandoning the objective.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import ARCHS, DEFAULT_ARCH, N_LOGITS, _bn_act
from .synth import CLASSES, CLS_INDEX

GEO_DIM = 6  # w/W, h/H, 4 side scores
IOU_FLOOR = 0.1     # iou targets below this train as exactly 0.0
REFINE_IOU = 0.3    # refinement L1 only for candidates matched at >= this
REFINE_BOUND = 0.25  # |delta| cap, in units of ROI width/height
_REFINE_MIN_PX = 8.0  # delta normalizer floor: max(w_or_h, 8) px
BAND_OBJ = 0.5      # obj-column BUCKET TAG for kept [neg_iou, pos_iou) live
#                     candidates (keep_band=True, iou objective only). Never
#                     a binary training target: the iou loss reads the soft
#                     target from ``ious``; train.py reads this only to
#                     bucket the pos/neg subsample.


class VerifierV2(nn.Module):
    """ROI verifier v2 (see module docstring). Input per ROI: POOLxPOOL
    pooled crop of the (cf + 6)-channel stack from
    ``TinyGUIDetector.predict_maps`` + GEO_DIM geometry scalars."""

    POOL = 7

    def __init__(self, arch: str | dict = DEFAULT_ARCH, cin: int | None = None,
                 r: int | None = None, hidden: int | None = None,
                 n_classes: int = len(CLASSES), objective: str = "binary"):
        super().__init__()
        if objective not in ("binary", "iou"):
            raise ValueError(f"objective must be 'binary' or 'iou', "
                             f"got {objective!r}")
        # "binary": obj head = P(TP@.5), legacy. "iou": obj head = predicted
        # best-IoU vs GT (quality estimator) and the refine head is live.
        # Not a parameter/buffer - persisted as a top-level ckpt key.
        self.objective = objective
        cfg = dict(ARCHS[arch]) if isinstance(arch, str) else dict(arch)
        cin = cin if cin is not None else cfg["cf"] + N_LOGITS
        r = r if r is not None else cfg["r"]
        hidden = hidden if hidden is not None else cfg["hidden"]
        self.reduce = nn.Sequential(nn.Conv2d(cin, r, 1, bias=False), _bn_act(r))
        self.conv1 = nn.Sequential(
            nn.Conv2d(r, r, 3, padding=1, bias=False), _bn_act(r))
        self.conv2 = nn.Sequential(                       # 7x7 -> 4x4
            nn.Conv2d(r, 2 * r, 3, stride=2, padding=1, bias=False),
            _bn_act(2 * r))
        self.fc1 = nn.Linear(2 * r * 16 + GEO_DIM, hidden)
        self.obj = nn.Linear(hidden, 1)
        self.cls = nn.Linear(hidden, n_classes)
        # box refinement: (dx0, dy0, dx1, dy1), tanh-bounded to
        # +-REFINE_BOUND, in units of max(roi_w, 8)/max(roi_h, 8) px
        self.refine = nn.Linear(hidden, 4)

    def pool_rois(self, stack: torch.Tensor, boxes, stride: int = 4):
        """stack (C, h, w) single image; boxes Nx4 full-res. Simple slice +
        adaptive pool (roi_align upgrade orthogonal, needs torchvision)."""
        _, h, w = stack.shape
        crops = []
        for (x0, y0, x1, y1) in boxes:
            a = int(np.clip(x0 // stride, 0, w - 1))
            b = int(np.clip(y0 // stride, 0, h - 1))
            c = int(np.clip(np.ceil(x1 / stride), a + 1, w))
            d = int(np.clip(np.ceil(y1 / stride), b + 1, h))
            crops.append(F.adaptive_avg_pool2d(
                stack[:, b:d, a:c].unsqueeze(0), self.POOL)[0])
        return torch.stack(crops) if crops else stack.new_zeros(
            (0, stack.shape[0], self.POOL, self.POOL))

    def forward(self, stack: torch.Tensor, boxes, geo: torch.Tensor,
                stride: int = 4):
        """Returns (obj_logits N, cls_logits NxC, deltas Nx4). Deltas are
        normalized refinement offsets in (-REFINE_BOUND, REFINE_BOUND);
        ``apply_refinement`` converts them to pixels."""
        z = self.conv2(self.conv1(self.reduce(
            self.pool_rois(stack, boxes, stride)))).flatten(1)
        z = F.silu(self.fc1(torch.cat([z, geo], dim=1)))
        deltas = REFINE_BOUND * torch.tanh(self.refine(z))
        return self.obj(z).squeeze(-1), self.cls(z), deltas

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_verifier_state(ver: VerifierV2, state: dict) -> None:
    """Load a verifier state dict, tolerating pre-iteration-5 (binary-era)
    checkpoints that lack the ``refine.*`` keys: the head keeps its init and
    is never used (detect() applies refinement only for objective="iou"
    checkpoints). An objective="iou" verifier missing those keys is REFUSED - 
    detect() would silently apply randomly-initialized deltas (up to
    +-REFINE_BOUND of every box). Any other mismatch still raises."""
    missing, unexpected = ver.load_state_dict(state, strict=False)
    refine_missing = [k for k in missing if k.startswith("refine.")]
    bad = [k for k in missing if not k.startswith("refine.")] + list(unexpected)
    if bad:
        raise RuntimeError(f"verifier checkpoint key mismatch: {bad}")
    if refine_missing and getattr(ver, "objective", "binary") == "iou":
        raise RuntimeError(
            f"objective='iou' verifier checkpoint lacks the refinement head "
            f"({refine_missing}); refusing to load - detect() would apply "
            f"randomly-initialized deltas. Only binary checkpoints may omit "
            f"refine.*")


class ROIVerifier(nn.Module):
    def __init__(self, c: int = 32, pool: int = 5, hidden: int = 96,
                 n_classes: int = len(CLASSES)):
        super().__init__()
        self.pool = pool
        self.fc1 = nn.Linear(c * pool * pool + GEO_DIM, hidden)
        self.obj = nn.Linear(hidden, 1)
        self.cls = nn.Linear(hidden, n_classes)

    def pool_rois(self, feat: torch.Tensor, boxes, stride: int = 4):
        """feat (C, h, w) single image; boxes Nx4 full-res. Simple slice +
        adaptive pool. TODO: swap for torchvision.ops.roi_align for speed and
        sub-cell alignment once torchvision is a dependency."""
        _, h, w = feat.shape
        crops = []
        for (x0, y0, x1, y1) in boxes:
            a = int(np.clip(x0 // stride, 0, w - 1))
            b = int(np.clip(y0 // stride, 0, h - 1))
            c = int(np.clip(np.ceil(x1 / stride), a + 1, w))
            d = int(np.clip(np.ceil(y1 / stride), b + 1, h))
            crops.append(F.adaptive_avg_pool2d(feat[:, b:d, a:c].unsqueeze(0),
                                               self.pool)[0])
        return torch.stack(crops) if crops else feat.new_zeros((0, feat.shape[0],
                                                                self.pool, self.pool))

    def forward(self, feat: torch.Tensor, boxes, geo: torch.Tensor,
                stride: int = 4):
        """Returns (obj_logits N, cls_logits NxC)."""
        r = self.pool_rois(feat, boxes, stride).flatten(1)
        z = F.silu(self.fc1(torch.cat([r, geo], dim=1)))
        return self.obj(z).squeeze(-1), self.cls(z)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------- mining ----
def geo_features(box, W: int, H: int, sides=(0.0, 0.0, 0.0, 0.0)):
    x0, y0, x1, y1 = box
    return [(x1 - x0) / W, (y1 - y0) / H, *sides]


def _jitter(box, amt: float = 2.0):
    x0, y0, x1, y1 = box
    j = lambda: random.uniform(-amt, amt)
    return (x0 + j(), y0 + j(), x1 + j(), y1 + j())


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ab - inter)


def iou_quality(box, gt_boxes):
    """(iou_target, gt_box or None) for one candidate: best IoU against GT,
    floored to exactly 0.0 below IOU_FLOOR; the matched GT box is returned
    only when the candidate qualifies for refinement (>= REFINE_IOU)."""
    best, bj = 0.0, -1
    for j, g in enumerate(gt_boxes):
        v = _iou(box, g)
        if v > best:
            best, bj = v, j
    if best < IOU_FLOOR:
        return 0.0, None
    return best, (gt_boxes[bj] if best >= REFINE_IOU else None)


def refine_target(box, gt_box):
    """Normalized refinement target (dx0, dy0, dx1, dy1): the per-side gap
    to the matched GT box in units of max(roi_w, 8)/max(roi_h, 8) px,
    clamped to the head's reachable +-REFINE_BOUND range."""
    x0, y0, x1, y1 = box
    sw = max(x1 - x0, _REFINE_MIN_PX)
    sh = max(y1 - y0, _REFINE_MIN_PX)
    raw = ((gt_box[0] - x0) / sw, (gt_box[1] - y0) / sh,
           (gt_box[2] - x1) / sw, (gt_box[3] - y1) / sh)
    return [float(np.clip(v, -REFINE_BOUND, REFINE_BOUND)) for v in raw]


def apply_refinement(box, delta, W: float, H: float):
    """Apply predicted deltas (normalized as in ``refine_target``) to a box;
    result is clamped to the image bounds and to positive width/height."""
    x0, y0, x1, y1 = box
    sw = max(x1 - x0, _REFINE_MIN_PX)
    sh = max(y1 - y0, _REFINE_MIN_PX)
    nx0 = min(max(x0 + float(delta[0]) * sw, 0.0), W - 1.0)
    ny0 = min(max(y0 + float(delta[1]) * sh, 0.0), H - 1.0)
    nx1 = min(max(x1 + float(delta[2]) * sw, nx0 + 1.0), float(W))
    ny1 = min(max(y1 + float(delta[3]) * sh, ny0 + 1.0), float(H))
    return (nx0, ny0, nx1, ny1)


def mine_rois(gt, W: int, H: int, n_franken: int = 24, n_random: int = 16,
              per_class_cap: int = 0, max_pos: int = 0):
    """Positives = jittered GT boxes (label = class). Negatives = frankenboxes
    (TL of one element + BR of another) and random boxes far from any GT.
    ``per_class_cap``/``max_pos`` (0 = off) bound the positives per screen - 
    class-balanced ROI sampling (design_recipe.md §5.3): without the cap 56%
    of class supervision is `label`.

    Returns (boxes, obj, cls, ious, gtb): ``ious`` are per-ROI soft IoU
    targets (objective="iou"; jittered positives score against their own GT
    box, negatives against the best GT, floored per ``iou_quality``) and
    ``gtb`` the matched GT box (or None below REFINE_IOU) for the
    refinement loss."""
    boxes, obj, cls, ious, gtb = [], [], [], [], []
    els = [e for e in gt.el if e["box"][2] - e["box"][0] > 6
           and e["box"][3] - e["box"][1] > 6]
    pos_els = els
    if per_class_cap or max_pos:
        pos_els = list(els)
        random.shuffle(pos_els)
        if per_class_cap:
            seen: dict = {}
            capped = []
            for e in pos_els:
                if seen.get(e["cls"], 0) < per_class_cap:
                    seen[e["cls"]] = seen.get(e["cls"], 0) + 1
                    capped.append(e)
            pos_els = capped
        if max_pos:
            pos_els = pos_els[:max_pos]
    for e in pos_els:
        jb = _jitter(e["box"])
        boxes.append(jb)
        obj.append(1.0)
        cls.append(CLS_INDEX[e["cls"]])
        v = _iou(jb, e["box"])  # the positive KNOWS its GT box
        ious.append(v if v >= IOU_FLOOR else 0.0)
        gtb.append(e["box"] if v >= REFINE_IOU else None)

    gt_boxes = [e["box"] for e in els]
    bordered = [e["box"] for e in els if e["border"]]
    tries = 0
    while len([o for o in obj if o == 0.0]) < n_franken and tries < 200 and len(bordered) >= 2:
        tries += 1
        a, b = random.sample(bordered, 2)
        cand = (a[0], a[1], b[2], b[3])
        if cand[2] - cand[0] < 10 or cand[3] - cand[1] < 10:
            continue
        if max(_iou(cand, g) for g in gt_boxes) < 0.5:
            boxes.append(cand)
            obj.append(0.0)
            cls.append(-1)
            q, g = iou_quality(cand, gt_boxes)
            ious.append(q)
            gtb.append(g)
    for _ in range(n_random):
        w = random.uniform(12, W * .5)
        h = random.uniform(12, H * .5)
        x0 = random.uniform(0, W - w)
        y0 = random.uniform(0, H - h)
        cand = (x0, y0, x0 + w, y0 + h)
        if max(_iou(cand, g) for g in gt_boxes) < 0.3:
            boxes.append(cand)
            obj.append(0.0)
            cls.append(-1)
            q, g = iou_quality(cand, gt_boxes)
            ious.append(q)
            gtb.append(g)
    return (boxes, np.array(obj, np.float32), np.array(cls, np.int64),
            np.array(ious, np.float32), gtb)


def label_decode_rois(dets, gt, pos_iou: float = 0.5, neg_iou: float = 0.3,
                      max_pos: int = 32, keep_band: bool = False,
                      rng=random):
    """Label live-decode candidates against GT (design_recipe.md §5.2):
    IoU >= pos_iou -> positive with the matched GT class; < neg_iou ->
    hard negative (real frankenboxes, off-by-half bands, reflection ghosts).

    The [neg_iou, pos_iou) band is dropped by default (``keep_band=False``,
    the binary objective: a TP@.5 label is genuinely ambiguous there). With
    ``keep_band=True`` (iou objective) those live candidates are KEPT as a
    third bucket - obj column = ``BAND_OBJ`` (a bucket tag, never a binary
    target), cls_t = -1 (out of the class CE), soft IoU target + matched GT
    box - because with soft IoU targets there is no ambiguity (the IoU IS
    the target), and this band is exactly the live mis-snapped geometry the
    refinement head's eligible regime (>= REFINE_IOU) exists for; synthetic
    frankenboxes are a different geometry family and cannot substitute.

    Positives beyond ``max_pos`` are subsampled by ``rng`` over ALL
    qualifying candidates - never the decode-score-order prefix, which
    (because proposal decode scores are capped) systematically
    under-represented band/cell/hit sources in the trained positives.

    Returns (boxes, obj, cls, sides, ious, gtb) - ``ious``/``gtb`` as in
    ``mine_rois`` (per-ROI soft IoU target + matched GT box or None)."""
    gt_boxes = [e["box"] for e in gt.el]
    gt_cls = [CLS_INDEX[e["cls"]] for e in gt.el]
    labeled = []
    for d in dets:
        best, bj = 0.0, -1
        for j, g in enumerate(gt_boxes):
            v = _iou(d.box, g)
            if v > best:
                best, bj = v, j
        labeled.append((d, best, bj))
    pos_idx = [i for i, (_, b, _) in enumerate(labeled) if b >= pos_iou]
    if len(pos_idx) > max_pos:
        pos_idx = rng.sample(pos_idx, max_pos)
    pos_idx = set(pos_idx)
    boxes, obj, cls, sides, ious, gtb = [], [], [], [], [], []
    for i, (d, best, bj) in enumerate(labeled):
        if best >= pos_iou:
            if i not in pos_idx:
                continue
            o, c = 1.0, gt_cls[bj]
        elif best < neg_iou:
            o, c = 0.0, -1
        elif keep_band:
            o, c = BAND_OBJ, -1
        else:
            continue  # binary objective: ignore band stays dropped
        boxes.append(d.box)
        obj.append(o)
        cls.append(c)
        sides.append(d.sides)
        ious.append(best if best >= IOU_FLOOR else 0.0)
        gtb.append(gt_boxes[bj] if best >= REFINE_IOU else None)
    return (boxes, np.array(obj, np.float32), np.array(cls, np.int64), sides,
            np.array(ious, np.float32), gtb)


def class_weights(counts, cap: float = 8.0) -> np.ndarray:
    """CE class weights ~ 1/sqrt(freq), normalized to mean 1 over the classes
    seen so far, capped (design_recipe.md §5.3). Unseen classes get 1.0."""
    counts = np.asarray(counts, np.float64)
    w = np.ones_like(counts)
    nz = counts > 0
    if nz.any():
        w[nz] = 1.0 / np.sqrt(counts[nz])
        w[nz] *= nz.sum() / w[nz].sum()
    return np.clip(w, 0.0, cap).astype(np.float32)


def verifier_loss(obj_logits, cls_logits, obj_t, cls_t, cls_weight=None):
    lo = F.binary_cross_entropy_with_logits(obj_logits, obj_t)
    pos = cls_t >= 0
    lc = (F.cross_entropy(cls_logits[pos], cls_t[pos], weight=cls_weight)
          if pos.any() else obj_logits.new_zeros(()))
    return lo + lc, lo.detach(), lc.detach()


def verifier_loss_iou(obj_logits, cls_logits, deltas, iou_t, cls_t,
                      ref_t, ref_m, cls_weight=None, refine_w: float = 1.0):
    """objective="iou": soft-target BCE on the obj head (target = best IoU
    vs GT, pre-floored), the unchanged class CE on positives (cls_t >= 0 =
    mined positives: live ones are IoU >= .5 by construction, jittered-GT
    ones are near-GT by construction but CAN sit below .5 on tiny boxes - 
    the IOU_FLOOR gates only the obj soft target, never cls_t), and masked
    L1 on the refinement deltas for candidates matched at >= REFINE_IOU
    (ref_m). Returns (total, iou_loss, cls_loss, refine_loss)."""
    lo = F.binary_cross_entropy_with_logits(obj_logits, iou_t)
    pos = cls_t >= 0
    lc = (F.cross_entropy(cls_logits[pos], cls_t[pos], weight=cls_weight)
          if pos.any() else obj_logits.new_zeros(()))
    lr = (F.l1_loss(deltas[ref_m], ref_t[ref_m])
          if ref_m.any() else obj_logits.new_zeros(()))
    return lo + lc + refine_w * lr, lo.detach(), lc.detach(), lr.detach()
