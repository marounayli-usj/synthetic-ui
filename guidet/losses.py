"""Losses for the dense stage. Everything is dense and well-conditioned:
every pixel of every synthetic screen carries a label, which is why a ~110K
parameter model converges from scratch without pretraining.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def heatmap_focal(logits, target, alpha: float = 2.0, beta: float = 4.0):
    """CornerNet-style penalty-reduced focal loss on gaussian heatmaps."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = (target >= 0.999).float()
    neg_w = (1.0 - target).pow(beta)
    loss_pos = -((1.0 - p) ** alpha) * torch.log(p) * pos
    loss_neg = -neg_w * (p ** alpha) * torch.log(1.0 - p) * (1.0 - pos)
    npos = pos.sum().clamp(min=1.0)
    return (loss_pos.sum() + loss_neg.sum()) / npos


def bce_map(logits, target, pos_weight: float = 12.0):
    pw = torch.as_tensor(pos_weight, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)


def offset_l1(pred_off, target_off, offmask):
    """L1 on sub-cell offsets, only at the exact corner cells."""
    m = torch.cat([offmask[:, :1].expand(-1, 2, -1, -1),
                   offmask[:, 1:2].expand(-1, 2, -1, -1)], dim=1)
    return (torch.abs(pred_off - target_off) * m).sum() / m.sum().clamp(min=1.0)


def masked_l1(pred, target, mask):
    """L1 under an aligned per-channel mask (bex: borderless perimeter cells)."""
    return (torch.abs(pred - target) * mask).sum() / mask.sum().clamp(min=1.0)


# mx/bex raised after the headline-1 run: corner/edge losses reached ~0 by
# step 3000 while mx/bex were still unconverged at the cosine tail - the
# exact columns (borderless@.9, button/dropdown AP) that lagged their
# ceilings.
DEFAULT_WEIGHTS = dict(tl=1.0, br=1.0, eh=1.0, ev=1.0, m=0.5, off=1.0,
                       mx=1.5, bex=2.0)


def total_loss(out: dict, tgt: dict, weights: dict | None = None) -> dict:
    """``out`` from TinyGUIDetector.forward, ``tgt`` a collated target batch."""
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    lg = out["logits"]
    parts = dict(
        tl=heatmap_focal(lg[:, 0], tgt["tl"]),
        br=heatmap_focal(lg[:, 1], tgt["br"]),
        eh=bce_map(lg[:, 2], tgt["eh"]),
        ev=bce_map(lg[:, 3], tgt["ev"]),
        m=bce_map(lg[:, 4], tgt["m"], pos_weight=3.0),
        mx=bce_map(lg[:, 5], tgt["mx"], pos_weight=3.0),
        off=offset_l1(out["off"], tgt["off"], tgt["offmask"]),
        bex=masked_l1(out["bex"], tgt["bex"], tgt["bexmask"]),
    )
    parts["total"] = sum(w[k] * v for k, v in parts.items())
    return parts
