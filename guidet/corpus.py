"""Batch-authored text corpus: loader + per-screen World sampler.

The corpus lives in ``guidet/corpus/*.json`` (one file per domain, schema in
``guidet/corpus/SCHEMA.md``, validated by ``scripts/validate_corpus.py``).
Files are loaded once at import, in sorted order for determinism, and any
malformed file fails loudly - silent text degradation would poison training
data the same way the old bitmap-font fallback did.

Strings may carry entity slots ({name} {org} {product} {project} {num}
{date} {email}); they are resolved per screen from a sampled **World**
(``sample_world``) so the same handful of names, one org, its email domain
and a couple of products recur within a screen, the way real software reads.
Slot filling itself lives in ``synth.fill_slots`` (it needs the screen Theme
and the shared month table).

No torch/numpy dependencies - pure stdlib, like grouping.py.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

_DIR = Path(__file__).resolve().parent / "corpus"

_REQUIRED_KEYS = ("domain", "lang", "entities", "strings")
_REQUIRED_ENTITIES = ("person", "org", "product", "project")

#: domain name -> {"entities": {...}, "strings": {...}} for lang == "en"
DOMAINS: dict[str, dict] = {}
#: lang ("ru"/"el") -> same structure, for the localized generic corpora
LANG_GENERIC: dict[str, dict] = {}


def _load() -> None:
    files = sorted(_DIR.glob("*.json"))
    if not files:
        raise RuntimeError(f"guidet.corpus: no corpus JSON found in {_DIR}")
    for p in files:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:  # fail loudly
            raise RuntimeError(f"guidet.corpus: malformed {p.name}: {e}")
        for k in _REQUIRED_KEYS:
            if k not in doc:
                raise RuntimeError(
                    f"guidet.corpus: {p.name} missing key {k!r}")
        for k in _REQUIRED_ENTITIES:
            if not doc["entities"].get(k):
                raise RuntimeError(
                    f"guidet.corpus: {p.name} missing entities.{k}")
        rec = {"entities": doc["entities"], "strings": doc["strings"]}
        if doc["lang"] == "en":
            DOMAINS[doc["domain"]] = rec
        else:
            LANG_GENERIC[doc["lang"]] = rec


_load()

if "generic" not in DOMAINS:
    raise RuntimeError("guidet.corpus: generic.json (lang=en) is required")

GENERIC = DOMAINS["generic"]
#: the 12 specific EN domains (generic excluded), sorted for determinism
EN_DOMAINS = sorted(d for d in DOMAINS if d != "generic")

#: ascii fallback stems for email domains / local parts derived from
#: non-Latin orgs/people (RU/EL worlds) - real software shows Latin emails
_LATIN_STEMS = ("vega", "atlas", "orbit", "nimbus", "quartz", "lumen",
                "delta", "polar", "cobalt", "mira")


def _ascii_slug(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isascii() and ch.isalnum())


def email_domain_for(org: str) -> str:
    """'Northwind Labs' -> 'northwindlabs.com' (Latin stem fallback for
    non-ASCII org names). Uses the global seeded random stream."""
    base = _ascii_slug(org)
    if len(base) < 3:
        base = random.choice(_LATIN_STEMS)
    tld = random.choice((".com", ".com", ".com", ".io", ".org", ".dev"))
    return base[:24] + tld


def sample_world(locale: str, domain: str | None = None) -> dict:
    """One coherent per-screen World, drawn from the GLOBAL seeded ``random``
    stream (called from ``Theme.__init__``; ``gen_screen`` may re-roll it for
    archetype affinity before any text is drawn).

    Latin screens get one of the 12 EN domains (uniform unless forced);
    Cyrillic/Greek screens use their localized generic corpus. Any other
    locale falls back to the EN domains (same convention as phrases.BANKS).
    """
    if locale == "cyrillic" and "ru" in LANG_GENERIC:
        dom, src = "generic", LANG_GENERIC["ru"]
    elif locale == "greek" and "el" in LANG_GENERIC:
        dom, src = "generic", LANG_GENERIC["el"]
    else:
        dom = domain if domain in DOMAINS else random.choice(EN_DOMAINS)
        src = DOMAINS[dom]
    ents = src["entities"]
    people = random.sample(ents["person"],
                           min(len(ents["person"]), random.randint(3, 5)))
    org = random.choice(ents["org"])
    products = random.sample(ents["product"],
                             min(len(ents["product"]), random.randint(2, 3)))
    projects = random.sample(ents["project"],
                             min(len(ents["project"]), random.randint(1, 2)))
    m0 = random.randint(1, 12)
    return dict(
        domain=dom,
        strings=src["strings"],
        people=people,
        org=org,
        products=products,
        projects=projects,
        email_domain=email_domain_for(org),
        year=random.randint(2019, 2026),
        m0=m0,
        m1=min(12, m0 + random.randint(0, 2)),
        currency=random.choice(("$", "$", "$", "€", "£")),
    )
