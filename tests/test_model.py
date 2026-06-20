import pytest

torch = pytest.importorskip("torch")

from guidet.model import TinyGUIDetector  # noqa: E402
from guidet.verifier import VerifierV2  # noqa: E402

# Parameter budget: half of
# YOLO26n's 2,572,280 params. Supersedes the original 250K budget.
BUDGET = 1_286_140


def test_param_budget():
    total = TinyGUIDetector().num_params + VerifierV2().num_params
    assert total <= BUDGET, f"{total:,} params exceeds the budget"
    # default config = C_1.25M, the param-saturating point verified in
    # out/analysis/scale_check.json (705,694 + 547,998) + the iteration-5
    # box-refinement head (hidden 208 * 4 + 4 = 836)
    assert total == 1_254_528, f"{total:,} != scale_check.json C_1.25M + 836"


def test_param_budget_h4_iou_config():
    # the iteration-5 training config: frozen w1 detector + wide verifier
    # (h4's r=64/hidden=480) with the refinement head and iou objective
    total = (TinyGUIDetector("w1").num_params
             + VerifierV2("w1", r=64, hidden=480, objective="iou").num_params)
    assert total <= BUDGET, f"{total:,} params exceeds the budget"
    assert total == 1_218_288, f"{total:,} != 109,694 + 1,108,594"


@torch.no_grad()
def test_forward_shapes():
    m = TinyGUIDetector()
    out = m(torch.rand(1, 3, 160, 320))
    assert out["logits"].shape == (1, 6, 40, 80)   # tl, br, eh, ev, m, mx
    assert out["off"].shape == (1, 4, 40, 80)
    assert out["bex"].shape == (1, 4, 40, 80)
    assert out["feat"].shape == (1, m.cfg["cf"], 40, 80)
    # bex range must match the labels.py convention (-0.75, 0.75)
    assert float(out["bex"].min()) > -0.75 and float(out["bex"].max()) < 0.75


def test_verifier_forward():
    m = TinyGUIDetector()
    v = VerifierV2()
    x = torch.rand(1, 3, 160, 320)
    maps, stack = m.predict_maps(x)
    assert stack.shape == (1, m.cfg["cf"] + 6, 40, 80)
    assert set(maps) >= {"tl", "br", "eh", "ev", "m", "mx", "off", "bex"}
    geo = torch.zeros(3, 6)
    obj, cls, deltas = v(stack[0], [(0, 0, 64, 32), (40, 40, 200, 100),
                                    (10, 90, 300, 150)], geo)
    assert obj.shape == (3,) and cls.shape == (3, 13)
    # refinement deltas: tanh-bounded normalized offsets
    assert deltas.shape == (3, 4)
    assert float(deltas.detach().abs().max()) <= 0.25
