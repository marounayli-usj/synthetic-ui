import pytest

torch = pytest.importorskip("torch")

from guidet.data import SCALES, SynthScreens, resolution_table  # noqa: E402


def test_resolution_table_multiple_of_16():
    for base in ((1280, 800), (1024, 640), (640, 480)):
        for w, h in resolution_table(*base):
            assert w % 16 == 0 and h % 16 == 0
    assert abs(sum(p for _, p in SCALES) - 1.0) < 1e-6


def test_loader_yields_batch_consistent_dims():
    """Within one batch every item must share dims (default collate)."""
    ds = SynthScreens(1024, 640, seed=3, batch=3, vary=True, nuisance=True)
    it = iter(ds)
    shapes = [next(it)[0].shape for _ in range(6)]
    assert shapes[0] == shapes[1] == shapes[2]
    assert shapes[3] == shapes[4] == shapes[5]
    for x in shapes:
        assert x[1] % 16 == 0 and x[2] % 16 == 0
