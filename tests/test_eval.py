import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from guidet.eval import evaluate, load_gt, preds_from_dir  # noqa: E402


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    from gen_dataset import generate
    root = tmp_path_factory.mktemp("evds")
    generate(root, n_train=0, n_val=3, seed0=11, W=640, H=480,
             fixed_scale=False, nuisance=True, procs=1)
    return root


def test_oracle_scores_perfect(ds):
    """GT fed back as predictions must saturate every box metric - the
    evaluator's self-consistency proof."""
    gts = load_gt(ds, "val")
    preds = preds_from_dir(ds / "labels" / "val", gts)  # conf defaults 1.0
    r = evaluate(gts, preds)
    assert r["AP50_agnostic"] > 0.99
    assert r["AP90_agnostic"] > 0.99   # 6-decimal txt rounding is ~0.001px
    assert r["mAP50"] > 0.99
    assert r["center_click_acc"] > 0.99
    assert r["op_recall"] > 0.99
    # parent-F1 ceiling < 1.0 by design: GT edges are the AUTHORED tree,
    # predicted edges are derived geometrically (same rule for every model)
    assert r["parent_f1"] > 0.6


def test_jitter_hurts_strict_iou_most(ds):
    gts = load_gt(ds, "val")
    preds = preds_from_dir(ds / "labels" / "val", gts)
    rng = random.Random(0)
    for plist in preds.values():
        for p in plist:
            x0, y0, x1, y1 = p["box"]
            j = lambda: rng.uniform(-3, 3)
            p["box"] = (x0 + j(), y0 + j(), x1 + j(), y1 + j())
    r = evaluate(gts, preds)
    assert r["AP90_agnostic"] < r["AP50_agnostic"]
    assert r["AP50_agnostic"] > 0.5


def test_missing_and_spurious_preds(ds):
    gts = load_gt(ds, "val")
    preds = preds_from_dir(ds / "labels" / "val", gts)
    stems = list(preds)
    preds[stems[0]] = []                                   # all missed
    preds[stems[1]] += [dict(cls=2, score=0.9,             # spurious
                             box=(5, 5, 60, 30))] * 5
    r = evaluate(gts, preds)
    assert 0.3 < r["AP50_agnostic"] < 1.0
    assert r["op_precision"] < 1.0 or r["op_recall"] < 1.0
