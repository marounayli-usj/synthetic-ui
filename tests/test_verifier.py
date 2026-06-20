"""Iteration-5 verifier tests: IoU-regression objective targets, the
box-refinement head, and binary-checkpoint backward compatibility."""
import random
import types

import pytest

torch = pytest.importorskip("torch")

from guidet.grouping import Detection  # noqa: E402
from guidet.model import TinyGUIDetector  # noqa: E402
from guidet.synth import CLS_INDEX  # noqa: E402
from guidet.verifier import (BAND_OBJ, IOU_FLOOR, REFINE_BOUND,  # noqa: E402
                             REFINE_IOU, VerifierV2, _iou, apply_refinement,
                             iou_quality, label_decode_rois, mine_rois,
                             refine_target, verifier_loss_iou)


def _gt(els):
    return types.SimpleNamespace(el=els)


# ------------------------------------------------- iou-target construction --
def test_iou_quality_exact_targets():
    gts = [(0.0, 0.0, 100.0, 100.0), (200.0, 200.0, 260.0, 240.0)]
    # exact match
    assert iou_quality((0, 0, 100, 100), gts) == (1.0, gts[0])
    # IoU 0.5: (0,0,100,50) vs gts[0] -> inter 5000 / union 10000
    q, g = iou_quality((0, 0, 100, 50), gts)
    assert q == pytest.approx(0.5) and g == gts[0]
    # IoU 0.2: below REFINE_IOU -> target kept, no GT box
    q, g = iou_quality((0, 0, 100, 20), gts)
    assert q == pytest.approx(0.2) and g is None
    # IoU 0.01: below the floor -> exactly 0.0
    assert iou_quality((0, 0, 10, 10), gts) == (0.0, None)
    # exactly at the floor boundary: IoU 0.1 stays 0.1
    q, g = iou_quality((0, 0, 100, 10), gts)
    assert q == pytest.approx(0.1) and g is None
    # second GT matches independently
    q, g = iou_quality((200, 200, 260, 240), gts)
    assert q == 1.0 and g == gts[1]


def test_label_decode_rois_iou_targets():
    gt = _gt([dict(box=(0.0, 0.0, 100.0, 100.0), cls="button", border=True),
              dict(box=(200.0, 200.0, 260.0, 240.0), cls="label",
                   border=False)])
    dets = [Detection(box=(0.0, 0.0, 100.0, 100.0), score=1.0, source="rect"),
            Detection(box=(0.0, 0.0, 100.0, 50.0), score=0.9, source="rect"),
            Detection(box=(0.0, 0.0, 100.0, 40.0), score=0.8,
                      source="rect"),                       # IoU .4: dropped
            Detection(box=(0.0, 0.0, 100.0, 20.0), score=0.7,
                      source="band"),                       # IoU .2: neg
            Detection(box=(0.0, 0.0, 10.0, 10.0), score=0.6,
                      source="blob")]                       # IoU .01: floor
    boxes, obj, cls, sides, ious, gtb = label_decode_rois(dets, gt)
    # default (binary objective): the .3-.5 ignore band stays dropped
    assert len(boxes) == 4
    assert obj.tolist() == [1.0, 1.0, 0.0, 0.0]
    assert cls.tolist() == [CLS_INDEX["button"], CLS_INDEX["button"], -1, -1]
    assert ious == pytest.approx([1.0, 0.5, 0.2, 0.0])
    assert gtb[0] == (0.0, 0.0, 100.0, 100.0)
    assert gtb[1] == (0.0, 0.0, 100.0, 100.0)
    assert gtb[2] is None and gtb[3] is None  # below REFINE_IOU


def test_label_decode_rois_keep_band():
    """keep_band=True (iou objective): [.3,.5) live candidates are kept as a
    third bucket - BAND_OBJ tag, no class, soft IoU target + matched GT box
    so the refinement head trains on live mis-snapped geometry."""
    gt = _gt([dict(box=(0.0, 0.0, 100.0, 100.0), cls="button", border=True),
              dict(box=(200.0, 200.0, 260.0, 240.0), cls="label",
                   border=False)])
    dets = [Detection(box=(0.0, 0.0, 100.0, 100.0), score=1.0, source="rect"),
            Detection(box=(0.0, 0.0, 100.0, 50.0), score=0.9, source="rect"),
            Detection(box=(0.0, 0.0, 100.0, 40.0), score=0.8,
                      source="rect"),                       # IoU .4: band
            Detection(box=(0.0, 0.0, 100.0, 20.0), score=0.7,
                      source="band"),                       # IoU .2: neg
            Detection(box=(0.0, 0.0, 10.0, 10.0), score=0.6,
                      source="blob")]                       # IoU .01: floor
    boxes, obj, cls, sides, ious, gtb = label_decode_rois(dets, gt,
                                                          keep_band=True)
    assert len(boxes) == 5
    assert obj.tolist() == [1.0, 1.0, BAND_OBJ, 0.0, 0.0]
    assert cls.tolist() == [CLS_INDEX["button"], CLS_INDEX["button"],
                            -1, -1, -1]  # band stays out of the class CE
    assert ious == pytest.approx([1.0, 0.5, 0.4, 0.2, 0.0])
    # the band candidate (IoU .4 >= REFINE_IOU) carries refine supervision
    assert gtb[2] == (0.0, 0.0, 100.0, 100.0)
    assert gtb[3] is None and gtb[4] is None


def test_label_decode_rois_samples_positives_not_prefix():
    """max_pos subsampling draws over ALL qualifying positives via rng - 
    not the decode-score-order prefix, which (decode sorts by score and
    proposal scores are capped) would starve proposal-source positives."""
    els = [dict(box=(float(i * 20), 0.0, float(i * 20 + 16), 16.0),
                cls="label", border=False) for i in range(40)]
    gt = _gt(els)
    # dets in decode-score order: the 20 highest-scoring are 'rect',
    # the capped-score tail is 'band' - a prefix would keep zero bands
    dets = [Detection(box=els[i]["box"], score=1.0 - i * 0.01,
                      source="rect" if i < 20 else "band")
            for i in range(40)]
    rng = random.Random(0)
    boxes, obj, cls, sides, ious, gtb = label_decode_rois(
        dets, gt, max_pos=16, keep_band=True, rng=rng)
    assert len(boxes) == 16 and (obj == 1.0).all()
    kept = {tuple(b) for b in boxes}
    band_boxes = {tuple(d.box) for d in dets[20:]}
    assert kept & band_boxes  # score-capped sources survive the subsample


def test_mine_rois_iou_targets():
    random.seed(7)
    gt = _gt([dict(box=(10.0, 10.0, 110.0, 60.0), cls="button", border=True),
              dict(box=(300.0, 200.0, 420.0, 260.0), cls="input", border=True),
              dict(box=(500.0, 50.0, 580.0, 70.0), cls="label", border=False)])
    boxes, obj, cls, ious, gtb = mine_rois(gt, 640, 480)
    assert len(boxes) == len(obj) == len(cls) == len(ious) == len(gtb)
    assert (ious >= 0.0).all() and (ious <= 1.0).all()
    # the floor: no target may live in (0, IOU_FLOOR)
    nz = ious[ious > 0.0]
    assert (nz >= IOU_FLOOR).all()
    # GT box attached iff the target qualifies for refinement
    for q, g in zip(ious, gtb):
        assert (g is not None) == (q >= REFINE_IOU)
    # jittered positives score against their own GT box
    for b, o, q, g in zip(boxes, obj, ious, gtb):
        if o == 1.0 and g is not None:
            assert q == pytest.approx(_iou(b, g))
    # negatives stay below the positive threshold by construction
    assert all(q < 0.5 for q, o in zip(ious, obj) if o == 0.0)


# ------------------------------------------------------- refinement deltas --
def test_refine_target_apply_roundtrip():
    box = (10.0, 10.0, 50.0, 50.0)
    gt_box = (12.0, 8.0, 55.0, 52.0)
    t = refine_target(box, gt_box)
    assert t == pytest.approx([2 / 40, -2 / 40, 5 / 40, 2 / 40])
    out = apply_refinement(box, t, 640, 480)
    assert out == pytest.approx(gt_box)
    # unreachable gap: target clamps at the head's +-REFINE_BOUND range
    far = refine_target(box, (200.0, 10.0, 400.0, 50.0))
    assert far[0] == REFINE_BOUND and far[2] == REFINE_BOUND
    # clamping: refined boxes stay in-image with positive width/height
    rb = apply_refinement((0.0, 0.0, 16.0, 16.0),
                          (-REFINE_BOUND, -REFINE_BOUND,
                           -REFINE_BOUND, -REFINE_BOUND), 640, 480)
    assert rb[0] >= 0.0 and rb[1] >= 0.0
    assert rb[2] > rb[0] and rb[3] > rb[1]
    rb = apply_refinement((624.0, 464.0, 640.0, 480.0),
                          (REFINE_BOUND,) * 4, 640, 480)
    assert rb[2] <= 640.0 and rb[3] <= 480.0 and rb[2] > rb[0] and rb[3] > rb[1]


def test_refinement_overfit_moves_toward_gt():
    """A tiny overfit loop on one fixed feature stack: applying the learned
    deltas must move every jittered candidate toward its GT box."""
    torch.manual_seed(0)
    ver = VerifierV2("w1", r=8, hidden=32, objective="iou")
    cin = 32 + 6  # w1 cf + N_LOGITS
    stack = torch.randn(cin, 40, 40)
    gt_box = (40.0, 40.0, 120.0, 100.0)
    cands = [(36.0, 44.0, 112.0, 96.0), (44.0, 36.0, 126.0, 104.0),
             (40.0, 46.0, 116.0, 92.0), (34.0, 40.0, 120.0, 108.0)]
    geo = torch.zeros(len(cands), 6)
    targets = torch.tensor([refine_target(b, gt_box) for b in cands])
    opt = torch.optim.Adam(ver.parameters(), lr=5e-3)
    ver.train()
    for _ in range(200):
        _, _, deltas = ver(stack, cands, geo)
        loss = torch.nn.functional.l1_loss(deltas, targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        _, _, deltas = ver(stack, cands, geo)
    assert float(deltas.abs().max()) <= REFINE_BOUND  # tanh-bounded
    for b, d in zip(cands, deltas.numpy()):
        refined = apply_refinement(b, d, 640, 480)
        assert _iou(refined, gt_box) > _iou(b, gt_box) + 0.02


def test_verifier_loss_iou_masking():
    obj_l = torch.zeros(3)
    cls_l = torch.zeros(3, 13)
    deltas = torch.zeros(3, 4)
    iou_t = torch.tensor([0.9, 0.2, 0.0])
    cls_t = torch.tensor([1, -1, -1])
    ref_t = torch.tensor([[0.1, 0.1, 0.1, 0.1], [0.0] * 4, [0.0] * 4])
    ref_m = torch.tensor([True, False, False])
    loss, lo, lc, lr = verifier_loss_iou(obj_l, cls_l, deltas, iou_t, cls_t,
                                         ref_t, ref_m)
    assert torch.isfinite(loss)
    assert lr.item() == pytest.approx(0.1)  # only the masked row counts
    # no refinement candidates -> refine loss exactly 0, loss still finite
    loss, _, _, lr = verifier_loss_iou(obj_l, cls_l, deltas, iou_t, cls_t,
                                       ref_t, torch.zeros(3, dtype=torch.bool))
    assert lr.item() == 0.0 and torch.isfinite(loss)


# ------------------------------------------------ checkpoint compatibility --
def test_legacy_binary_ckpt_loads(tmp_path):
    """A pre-iteration-5 verifier checkpoint (no refine.* keys, no objective
    field) must still load and identify as objective='binary' (detect() then
    never applies refinement and keeps the legacy score modes)."""
    from guidet.infer import load_models
    det = TinyGUIDetector("w1")
    torch.save(dict(model=det.state_dict(), arch="w1"), tmp_path / "d.pt")
    ver = VerifierV2("w1")
    legacy = {k: v for k, v in ver.state_dict().items()
              if not k.startswith("refine.")}
    torch.save(dict(model=legacy, arch="w1", ver_cfg={}), tmp_path / "v.pt")
    model, lver = load_models(str(tmp_path / "d.pt"), str(tmp_path / "v.pt"),
                              "cpu")
    assert lver.objective == "binary"
    with torch.no_grad():
        _, stack = model.predict_maps(torch.rand(1, 3, 64, 64))
        obj, cls, deltas = lver(stack[0], [(0, 0, 32, 32)], torch.zeros(1, 6))
    assert obj.shape == (1,) and cls.shape == (1, 13)


def test_iou_ckpt_objective_roundtrip(tmp_path):
    from guidet.infer import load_models
    det = TinyGUIDetector("w1")
    torch.save(dict(model=det.state_dict(), arch="w1"), tmp_path / "d.pt")
    ver = VerifierV2("w1", r=8, hidden=32, objective="iou")
    torch.save(dict(model=ver.state_dict(), arch="w1",
                    ver_cfg=dict(r=8, hidden=32), objective="iou"),
               tmp_path / "v.pt")
    _, lver = load_models(str(tmp_path / "d.pt"), str(tmp_path / "v.pt"),
                          "cpu")
    assert lver.objective == "iou"


def test_iou_ckpt_missing_refine_head_refused(tmp_path):
    """An objective='iou' checkpoint without refine.* keys must NOT load:
    detect() would silently apply randomly-initialized deltas."""
    from guidet.infer import load_models
    det = TinyGUIDetector("w1")
    torch.save(dict(model=det.state_dict(), arch="w1"), tmp_path / "d.pt")
    ver = VerifierV2("w1", r=8, hidden=32, objective="iou")
    state = {k: v for k, v in ver.state_dict().items()
             if not k.startswith("refine.")}
    torch.save(dict(model=state, arch="w1", ver_cfg=dict(r=8, hidden=32),
                    objective="iou"), tmp_path / "v.pt")
    with pytest.raises(RuntimeError, match="refine"):
        load_models(str(tmp_path / "d.pt"), str(tmp_path / "v.pt"), "cpu")


# ----------------------------------------------- detect() iou-mode contract --
def test_resolve_obj_thresh_defaults():
    """iou ckpts default to the SAME low 0.05 gate the h4 --calibration
    baseline used (the PR sweep sets the operating point, not the gate)."""
    from guidet.infer import (OBJ_THRESH_BINARY, OBJ_THRESH_IOU,
                              resolve_obj_thresh)
    assert OBJ_THRESH_IOU == 0.05 and OBJ_THRESH_BINARY == 0.5
    assert resolve_obj_thresh(None, iou_mode=True) == OBJ_THRESH_IOU
    assert resolve_obj_thresh(None, iou_mode=False) == OBJ_THRESH_BINARY
    assert resolve_obj_thresh(0.3, iou_mode=True) == 0.3


def test_detect_iou_mode_gate_refine_dedupe(monkeypatch):
    """End-to-end contract of detect()'s iou branch: the default gate keeps
    the PR tail (0.05, not 0.5); refinement is applied only at predicted
    IoU >= REFINE_IOU (below = unsupervised extrapolation); refined boxes
    are re-deduped (invariant 2's IoU>0.92 rule); ranking is predicted IoU."""
    from PIL import Image

    import guidet.infer as infer
    fixed = [((10.0, 10.0, 50.0, 50.0), 0.9, "rect"),
             ((12.0, 12.0, 52.0, 52.0), 0.8, "rect"),
             ((100.0, 100.0, 140.0, 140.0), 0.7, "band"),
             ((200.0, 200.0, 240.0, 240.0), 0.6, "blob")]
    monkeypatch.setattr(
        infer, "detect_from_maps",
        lambda maps, stride=4, **kw: [Detection(box=b, score=s, source=src)
                                      for b, s, src in fixed])

    class FakeVer:
        objective = "iou"

        def __call__(self, stack, boxes, geo, stride=4):
            p = torch.tensor([0.8, 0.7, 0.2, 0.03])  # predicted IoU
            deltas = torch.tensor([[0.05] * 4,   # moves box 1 onto box 2
                                   [0.0] * 4,
                                   [0.2] * 4,    # < REFINE_IOU: must NOT run
                                   [0.0] * 4])
            return torch.log(p / (1 - p)), torch.zeros(4, 13), deltas

    model = TinyGUIDetector("w1")
    dets = infer.detect(Image.new("RGB", (256, 256)), model, FakeVer(), "cpu")
    # box 4 (0.03 < default 0.05 gate) dropped; box 1 refined by 0.05*40=2px
    # onto box 2 -> the near-identical pair is re-deduped, higher predicted
    # IoU survives; box 3 (0.2 < REFINE_IOU) kept but UNREFINED
    assert len(dets) == 2
    scores = sorted(d.score for d in dets)
    assert scores == pytest.approx([0.2, 0.8])
    by_score = {round(d.score, 2): d for d in dets}
    assert by_score[0.8].box == pytest.approx((12.0, 12.0, 52.0, 52.0))
    assert by_score[0.2].box == (100.0, 100.0, 140.0, 140.0)
