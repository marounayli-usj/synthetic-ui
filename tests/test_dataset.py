import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gen_dataset import generate, screen_config, yolo_lines  # noqa: E402

from guidet.data import FolderScreens  # noqa: E402
from guidet.synth import CLASSES, gen_screen  # noqa: E402


@pytest.fixture(scope="module")
def tiny_ds(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    generate(root, n_train=2, n_val=1, seed0=7, W=640, H=480,
             fixed_scale=False, nuisance=True, procs=1)
    return root


def test_layout_and_yaml(tiny_ds):
    assert len(list((tiny_ds / "images/train").glob("*.png"))) == 2
    assert len(list((tiny_ds / "images/val").glob("*.png"))) == 1
    y = (tiny_ds / "data.yaml").read_text()
    assert "train: images/train" in y
    for c in CLASSES:
        assert c in y


def test_yolo_txt_matches_sidecar(tiny_ds):
    for txt in (tiny_ds / "labels/train").glob("*.txt"):
        doc = json.loads((tiny_ds / "gt/train" / f"{txt.stem}.json").read_text())
        W, H = doc["width"], doc["height"]
        lines = [ln.split() for ln in txt.read_text().splitlines() if ln]
        # same count as clamped non-degenerate GT boxes, boxes normalized
        assert len(lines) == len(doc["el"])
        for ln, e in zip(lines, doc["el"]):
            x0, y0, x1, y1 = e["box"]
            assert int(ln[0]) == CLASSES.index(e["cls"])
            assert abs(float(ln[1]) * W - (x0 + x1) / 2) < .51
            assert abs(float(ln[3]) * W - (x1 - x0)) < .51
            assert 0 <= float(ln[1]) <= 1 and 0 <= float(ln[4]) <= 1


def test_yolo_txt_matches_fresh_render(tiny_ds):
    """The on-disk labels must equal a fresh render of the same seed/config
    (resumability contract)."""
    txt = sorted((tiny_ds / "labels/train").glob("*.txt"))[0]
    seed = int(txt.stem)
    sc, nz = screen_config(seed, fixed_scale=False, nuisance=True)
    _, gt, _ = gen_screen(640, 480, seed=seed, scale=sc, nuisance=nz)
    assert txt.read_text() == "\n".join(yolo_lines(gt, 640, 480)) + "\n"


def test_folder_loader_roundtrip(tiny_ds):
    ds = FolderScreens(tiny_ds, "train")
    assert len(ds) == 2
    x, t = ds[0]
    assert x.shape == (3, 480, 640)
    assert t["tl"].shape == (120, 160)
    assert t["m"].sum() > 0 and t["eh"].sum() > 0


def test_sidecar_meta_matches_rerender(tiny_ds):
    """Sidecars carry the meta enrichment (text/state/interactive) and it is
    bit-identical to a fresh render of the same seed/config."""
    docs = [(js, json.loads(js.read_text()))
            for js in sorted((tiny_ds / "gt/train").glob("*.json"))]
    all_el = [e for _, doc in docs for e in doc["el"]]
    # sanity over the whole tiny set (a single sparse screen may lack a kind)
    assert all(isinstance(e.get("meta"), dict) for e in all_el)
    assert any(e["meta"].get("text") for e in all_el)
    assert any(e["meta"]["interactive"] for e in all_el)
    assert any(not e["meta"]["interactive"] for e in all_el)
    for js, doc in docs:  # determinism is per-screen
        seed = int(js.stem)
        sc, nz = screen_config(seed, fixed_scale=False, nuisance=True)
        _, gt, _ = gen_screen(640, 480, seed=seed, scale=sc, nuisance=nz)
        assert [e["meta"] for e in doc["el"]] == [e["meta"] for e in gt.el]
        # drawn text recorded for every text-bearing label element
        for e in gt.el:
            if e["cls"] == "label" and "text" in e["meta"]:
                assert isinstance(e["meta"]["text"], str) and e["meta"]["text"]


def test_folder_loader_preserves_meta(tiny_ds):
    ds = FolderScreens(tiny_ds, "train")
    _, gtv = ds.raw(0)
    assert all(isinstance(e.get("meta"), dict) for e in gtv.el)
    assert any(e["meta"].get("interactive") for e in gtv.el)
