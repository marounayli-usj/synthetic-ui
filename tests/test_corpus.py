"""Round-5 corpus integration: loader, slot filling, meta texts, determinism."""
import random
import re

from guidet import corpus
from guidet.synth import Theme, fill_slots, gen_screen

_SLOT = re.compile(r"\{(name|org|product|project|num|date|email)\}")


def test_corpus_loader_loads_all_files():
    # 15 files: 12 specific EN domains + generic EN + generic RU/EL
    assert len(corpus.EN_DOMAINS) == 12
    assert len(corpus.DOMAINS) == 13 and "generic" in corpus.DOMAINS
    assert sorted(corpus.LANG_GENERIC) == ["el", "ru"]
    for rec in list(corpus.DOMAINS.values()) + list(
            corpus.LANG_GENERIC.values()):
        for k in ("person", "org", "product", "project"):
            assert rec["entities"][k]
        for cat in ("headings", "body", "buttons", "settings_rows",
                    "table_headers", "cell_values", "chat", "notifications",
                    "errors_empty", "placeholders"):
            assert rec["strings"][cat]


def test_fill_slots_resolves_everything():
    random.seed(123)
    t = Theme()
    slotted = [s for rec in (list(corpus.DOMAINS.values())
                             + list(corpus.LANG_GENERIC.values()))
               for v in rec["strings"].values() for s in v if "{" in s]
    assert len(slotted) > 500
    for s in random.sample(slotted, 500):
        out = fill_slots(t, s)
        assert "{" not in out, (s, out)
        assert out  # never empties a string


def test_rendered_meta_has_no_unfilled_slots():
    # code/status banks legitimately contain brace tokens ("{}", "{"), so the
    # slot-pattern check runs everywhere; the strict no-'{' check runs on
    # archetypes that never draw code tokens
    for seed in range(8):
        _, gt, _ = gen_screen(1280, 800, seed=seed)
        for e in gt.el:
            txt = e["meta"].get("text")
            if txt:
                assert not _SLOT.search(txt), (seed, txt)
    for arch in ("chat", "email", "settings", "dashboard"):
        for seed in (3, 41):
            _, gt, _ = gen_screen(1280, 800, seed=seed, archetype=arch)
            for e in gt.el:
                txt = e["meta"].get("text")
                if txt:
                    assert "{" not in txt, (arch, seed, txt)


def test_deterministic_with_corpus():
    for arch in ("email", "chat"):
        ia, a, ta = gen_screen(1280, 800, seed=77, archetype=arch,
                               nuisance=True)
        ib, b, tb = gen_screen(1280, 800, seed=77, archetype=arch,
                               nuisance=True)
        assert ta.world == tb.world
        assert [e["box"] for e in a.el] == [e["box"] for e in b.el]
        assert [e["meta"] for e in a.el] == [e["meta"] for e in b.el]
        assert ia.tobytes() == ib.tobytes()
