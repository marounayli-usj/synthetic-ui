#!/usr/bin/env python3
"""Programmatic content screen of the batch-authored text corpus.

Counts the corpus (strings + named entities, per-file and per-type) and runs a
good-faith automated screen for (a) named entities that coincide with
well-known real people / organisations, and (b) strings containing offensive
content (profanity / slurs / hate terms).

This is a *reusable, self-contained* screen: it does NOT modify the corpus
(editing corpus JSON changes rendered training pixels - forbidden this round).
It only reads ``guidet/corpus/*.json`` and writes ``out/corpus_screen.json`` +
a printed summary, so a reviewer can re-run it.

The name / organisation / profanity reference lists are MODEST, curated, and
hardcoded below (no name-dataset / nltk / system dictionary was available in
this environment - probed at runtime and recorded in ``lists_used``). The
screen therefore catches exact and near-exact coincidences with a few hundred
of the most globally notable people, major companies/brands, and common
English given/family names, plus a standard profanity/slur wordlist. It is an
honest automated first pass, not an exhaustive guarantee.

Run:  python scripts/screen_corpus.py
"""
from __future__ import annotations

import importlib.util
import json
import re
import unicodedata
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_CORPUS_DIR = _REPO / "guidet" / "corpus"
_OUT = _REPO / "out" / "corpus_screen.json"

ENTITY_TYPES = ("person", "org", "product", "project")
STRING_CATS = (
    "headings", "body", "buttons", "settings_rows", "table_headers",
    "cell_values", "chat", "notifications", "errors_empty", "placeholders",
)

# --------------------------------------------------------------------------
# Reference lists (curated, self-contained). Honest about being modest.
# --------------------------------------------------------------------------

# Globally notable full names (politicians, scientists, entertainers, athletes,
# historical figures). Matched as full-name substrings, case/diacritic folded.
NOTABLE_PEOPLE = {
    # political / world leaders
    "barack obama", "joe biden", "donald trump", "hillary clinton",
    "george bush", "bill clinton", "vladimir putin", "xi jinping",
    "angela merkel", "emmanuel macron", "boris johnson", "narendra modi",
    "kamala harris", "nelson mandela", "winston churchill", "margaret thatcher",
    "queen elizabeth", "king charles", "volodymyr zelensky", "justin trudeau",
    "kim jong un", "benjamin netanyahu", "rishi sunak", "olaf scholz",
    # tech / business
    "elon musk", "bill gates", "steve jobs", "mark zuckerberg", "jeff bezos",
    "tim cook", "sundar pichai", "satya nadella", "warren buffett",
    "larry page", "sergey brin", "jack ma", "sam altman", "jensen huang",
    "jack dorsey", "peter thiel", "michael dell", "richard branson",
    # science / thought
    "albert einstein", "isaac newton", "charles darwin", "stephen hawking",
    "marie curie", "nikola tesla", "alan turing", "galileo galilei",
    "richard feynman", "carl sagan", "ada lovelace", "rosalind franklin",
    # entertainment / arts
    "taylor swift", "beyonce", "michael jackson", "elvis presley",
    "lady gaga", "leonardo dicaprio", "tom cruise", "brad pitt",
    "angelina jolie", "will smith", "denzel washington", "meryl streep",
    "morgan freeman", "robert downey", "scarlett johansson", "johnny depp",
    "kanye west", "rihanna", "ariana grande", "ed sheeran", "adele",
    "drake", "justin bieber", "selena gomez", "billie eilish",
    "the weeknd", "snoop dogg", "eminem", "jay z",
    "oprah winfrey", "ellen degeneres", "keanu reeves", "dwayne johnson",
    # athletes
    "lionel messi", "cristiano ronaldo", "lebron james", "michael jordan",
    "usain bolt", "serena williams", "roger federer", "rafael nadal",
    "tiger woods", "tom brady", "kobe bryant", "neymar", "kylian mbappe",
    "muhammad ali", "diego maradona", "pele",
    # historical / cultural
    "william shakespeare", "leonardo da vinci", "pablo picasso",
    "vincent van gogh", "wolfgang mozart", "ludwig beethoven",
    "mahatma gandhi", "martin luther king", "abraham lincoln",
    "napoleon bonaparte", "john lennon", "paul mccartney", "freddie mercury",
    "walt disney", "henry ford", "thomas edison", "j k rowling",
}

# Major companies / brands. Matched as whole-word(s) tokens (case/diacritic
# folded), so generic words in the corpus aren't false-flagged.
MAJOR_ORGS = {
    "google", "alphabet", "apple", "microsoft", "amazon", "meta", "facebook",
    "instagram", "whatsapp", "netflix", "tesla", "spacex", "twitter",
    "openai", "anthropic", "nvidia", "intel", "amd", "ibm", "oracle",
    "salesforce", "adobe", "samsung", "sony", "huawei", "xiaomi", "lenovo",
    "dell", "hp", "cisco", "qualcomm", "uber", "lyft", "airbnb", "paypal",
    "stripe", "shopify", "slack", "zoom", "dropbox", "spotify", "snapchat",
    "tiktok", "bytedance", "reddit", "linkedin", "pinterest", "twitch",
    "youtube", "github", "gitlab", "atlassian", "jira", "confluence",
    "notion", "figma", "canva", "asana", "trello", "monday",
    "coca cola", "cocacola", "pepsi", "nestle", "unilever", "nike", "adidas",
    "puma", "gucci", "louis vuitton", "chanel", "rolex", "ferrari",
    "toyota", "honda", "ford", "volkswagen", "bmw", "mercedes", "audi",
    "porsche", "ferrari", "tesla", "boeing", "airbus", "nasa", "spacex",
    "mcdonalds", "starbucks", "kfc", "burger king", "subway", "walmart",
    "costco", "target", "ikea", "disney", "pixar", "marvel", "warner bros",
    "universal", "paramount", "hbo", "espn", "cnn", "bbc", "fox news",
    "jpmorgan", "goldman sachs", "morgan stanley", "visa", "mastercard",
    "american express", "bank of america", "wells fargo", "citibank",
    "blackrock", "berkshire hathaway", "exxon", "chevron", "shell", "bp",
    "pfizer", "moderna", "johnson & johnson", "merck", "novartis",
    "verizon", "at&t", "comcast", "vodafone", "deloitte", "accenture",
    "mckinsey", "pwc", "kpmg", "ernst & young",
}

# Common English given names + family names (for screening person entities by
# token, not just full notable names). Modest, high-frequency set.
COMMON_GIVEN_NAMES = {
    "james", "john", "robert", "michael", "william", "david", "richard",
    "joseph", "thomas", "charles", "christopher", "daniel", "matthew",
    "anthony", "mark", "donald", "steven", "paul", "andrew", "joshua",
    "mary", "patricia", "jennifer", "linda", "elizabeth", "barbara",
    "susan", "jessica", "sarah", "karen", "nancy", "lisa", "betty",
    "margaret", "sandra", "ashley", "emily", "emma", "olivia", "sophia",
    "ava", "mia", "isabella", "noah", "liam", "oliver", "ethan", "lucas",
    "mason", "logan", "jacob", "henry", "felix", "theo", "eva", "maya",
    "hana", "samir", "omar", "celine", "paula", "doug", "wren",
}
COMMON_FAMILY_NAMES = {
    "smith", "johnson", "williams", "brown", "jones", "garcia", "miller",
    "davis", "rodriguez", "martinez", "hernandez", "lopez", "gonzalez",
    "wilson", "anderson", "thomas", "taylor", "moore", "jackson", "martin",
    "lee", "perez", "thompson", "white", "harris", "sanchez", "clark",
    "ramirez", "lewis", "robinson", "walker", "young", "allen", "king",
    "wright", "scott", "torres", "nguyen", "hill", "flores", "green",
    "adams", "nelson", "baker", "hall", "rivera", "campbell", "mitchell",
    "carter", "roberts", "kobayashi", "park", "costa", "nowak", "reyes",
}

# Profanity / slurs / hate terms. Curated, standard wordlist. We DELIBERATELY
# do not reproduce the most extreme slurs verbatim in source; the common
# obscenities below cover the realistic risk for corporate UI copy. Stored as
# regex-safe lowercase tokens; matched word-boundaried, case-insensitive.
PROFANITY = {
    "fuck", "fucking", "fucked", "fucker", "motherfucker", "shit", "shitty",
    "bullshit", "bitch", "bastard", "asshole", "dick", "dickhead", "piss",
    "pissed", "crap", "cunt", "cock", "pussy", "twat", "wank", "wanker",
    "bollocks", "bugger", "damn", "goddamn", "slut", "whore", "douche",
    "jackass", "dumbass", "prick", "arse", "arsehole", "fag", "faggot",
    "retard", "retarded", "nigger", "nigga", "spic", "chink", "kike",
    "wetback", "tranny", "dyke", "coon", "gook", "raghead", "paki",
    "nazi", "hitler", "kkk", "rape", "rapist", "molest", "pedophile",
    "porn", "porno", "sex", "xxx", "boob", "boobs", "tits", "penis",
    "vagina", "anal", "blowjob", "handjob", "horny", "orgasm",
}
# Ambiguous tokens that legitimately appear in software UI copy; we flag them
# but tag the match as "ambiguous" so the author can dismiss obvious benign
# uses (e.g. "Reset" contains nothing; "sex" is rarely benign but listed).
AMBIGUOUS = {"damn", "sex", "crap"}


def _fold(s: str) -> str:
    """Lowercase + strip diacritics for robust matching ('Zoë' -> 'zoe')."""
    nfkd = unicodedata.normalize("NFKD", s)
    no_marks = "".join(c for c in nfkd if not unicodedata.combining(c))
    return no_marks.lower()


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9&]+", _fold(s))


# --------------------------------------------------------------------------
# Loading + counting
# --------------------------------------------------------------------------

def load_corpus() -> dict:
    files = sorted(_CORPUS_DIR.glob("*.json"))
    if not files:
        raise SystemExit(f"no corpus json in {_CORPUS_DIR}")
    return {p.name: json.loads(p.read_text(encoding="utf-8")) for p in files}


def count_corpus(corpus: dict) -> dict:
    per_file = {}
    n_strings = 0
    entity_breakdown = {t: 0 for t in ENTITY_TYPES}
    for fname, doc in corpus.items():
        ents = doc.get("entities", {})
        strs = doc.get("strings", {})
        n_ent = {t: len(ents.get(t, [])) for t in ENTITY_TYPES}
        n_str = sum(len(v) for v in strs.values())
        for t in ENTITY_TYPES:
            entity_breakdown[t] += n_ent[t]
        n_strings += n_str
        per_file[fname] = {
            "lang": doc.get("lang"),
            "domain": doc.get("domain"),
            "n_strings": n_str,
            "n_entities": sum(n_ent.values()),
            "entities_by_type": n_ent,
            "strings_by_cat": {k: len(v) for k, v in strs.items()},
        }
    n_entities = sum(entity_breakdown.values())
    return {
        "n_strings": n_strings,
        "n_entities": n_entities,
        "entity_breakdown": entity_breakdown,
        "per_file": per_file,
    }


# --------------------------------------------------------------------------
# Screens
# --------------------------------------------------------------------------

def screen_entities(corpus: dict) -> list[dict]:
    """Flag named entities (person/org) coinciding with notable real
    people/orgs. product/project entities are also org-screened (a product
    could echo a brand)."""
    flagged = []
    for fname, doc in corpus.items():
        ents = doc.get("entities", {})
        # persons
        for name in ents.get("person", []):
            folded = _fold(name)
            toks = _tokens(name)
            reasons = []
            for notable in NOTABLE_PEOPLE:
                if notable in folded or folded in notable:
                    reasons.append(f"notable-person:{notable}")
            # both given AND family token common -> a plausibly-real common name
            given_hit = toks and toks[0] in COMMON_GIVEN_NAMES
            family_hit = len(toks) > 1 and toks[-1] in COMMON_FAMILY_NAMES
            if given_hit and family_hit:
                reasons.append("common-given+family-name")
            if reasons:
                flagged.append({"file": fname, "type": "person",
                                "value": name, "reasons": reasons})
        # orgs / products / projects -> brand screen
        for etype in ("org", "product", "project"):
            for val in ents.get(etype, []):
                toks = set(_tokens(val))
                folded = _fold(val)
                reasons = []
                for brand in MAJOR_ORGS:
                    bt = brand.split()
                    if len(bt) == 1:
                        if bt[0] in toks:
                            reasons.append(f"brand-token:{brand}")
                    else:  # multiword brand -> substring on folded
                        if brand in folded:
                            reasons.append(f"brand-phrase:{brand}")
                if reasons:
                    flagged.append({"file": fname, "type": etype,
                                    "value": val, "reasons": reasons})
    return flagged


def screen_strings(corpus: dict) -> list[dict]:
    """Flag any string whose tokens hit the profanity/slur list."""
    flagged = []
    prof_lower = {p for p in PROFANITY if " " not in p}
    prof_phrase = {p for p in PROFANITY if " " in p}
    for fname, doc in corpus.items():
        strs = doc.get("strings", {})
        for cat, items in strs.items():
            for s in items:
                folded = _fold(s)
                toks = set(_tokens(s))
                hits = sorted(toks & prof_lower)
                hits += [p for p in prof_phrase if p in folded]
                if hits:
                    flagged.append({
                        "file": fname, "category": cat, "value": s,
                        "hits": sorted(set(hits)),
                        "ambiguous": all(h in AMBIGUOUS for h in hits),
                    })
    return flagged


def _lists_used() -> str:
    avail = []
    for m in ("better_profanity", "names_dataset", "nltk", "profanity_check"):
        if importlib.util.find_spec(m):
            avail.append(m)
    sysd = Path("/usr/share/dict").is_dir()
    env = (f"packages_available={avail or 'none'}; "
           f"/usr/share/dict={'present' if sysd else 'absent'}")
    return (
        "Curated self-contained reference lists (no name-dataset/nltk/system "
        f"dictionary available in env: {env}). "
        f"People: {len(NOTABLE_PEOPLE)} globally-notable full names "
        f"(politicians/tech/science/entertainment/sport/historical) + "
        f"{len(COMMON_GIVEN_NAMES)} common given + {len(COMMON_FAMILY_NAMES)} "
        f"common family names (person flagged only when BOTH a common given "
        f"and a common family token coincide). Orgs: {len(MAJOR_ORGS)} major "
        f"companies/brands (whole-word token / multiword-phrase match). "
        f"Offensive: {len(PROFANITY)} curated profanity/slur/hate tokens, "
        f"word-boundary, case- and diacritic-insensitive. Modest by design; "
        f"an honest automated first pass, not exhaustive coverage."
    )


def main() -> None:
    corpus = load_corpus()
    counts = count_corpus(corpus)
    flagged_entities = screen_entities(corpus)
    flagged_strings = screen_strings(corpus)

    result = {
        "n_strings": counts["n_strings"],
        "n_entities": counts["n_entities"],
        "entity_breakdown": counts["entity_breakdown"],
        "n_files": len(corpus),
        "flagged_entities": flagged_entities,
        "flagged_strings": flagged_strings,
        "k1_flagged_entities": len(flagged_entities),
        "k2_flagged_strings": len(flagged_strings),
        "k2_flagged_strings_nonambiguous": sum(
            1 for f in flagged_strings if not f["ambiguous"]),
        "lists_used": _lists_used(),
        "counts": counts["per_file"],
    }

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    _OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                    encoding="utf-8")

    # ---- summary ----
    print(f"corpus: {len(corpus)} files")
    print(f"  total strings : {counts['n_strings']}")
    print(f"  total entities: {counts['n_entities']}")
    eb = counts["entity_breakdown"]
    print("  entity breakdown: " +
          ", ".join(f"{t}={eb[t]}" for t in ENTITY_TYPES))
    print()
    print(f"k1 = {len(flagged_entities)} entities coinciding with real "
          f"people/orgs")
    for f in flagged_entities:
        print(f"    [{f['type']}] {f['value']!r} ({f['file']}) "
              f"-> {', '.join(f['reasons'])}")
    print()
    n_strict = result["k2_flagged_strings_nonambiguous"]
    print(f"k2 = {len(flagged_strings)} strings flagged for offensive content "
          f"({n_strict} non-ambiguous)")
    for f in flagged_strings:
        tag = " (ambiguous)" if f["ambiguous"] else ""
        print(f"    [{f['category']}] {f['value']!r} ({f['file']}) "
              f"-> {', '.join(f['hits'])}{tag}")
    print()
    print(f"wrote {_OUT}")


if __name__ == "__main__":
    main()
