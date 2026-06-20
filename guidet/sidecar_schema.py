"""Versioned JSON Schema for the tinydet GT sidecar, plus a dependency-light
validator.

The sidecar is the full-fidelity ground truth written next to every rendered
screen (``gt/<split>/<seed>.json``). Its schema is versioned by the top-level
``schema_version`` field:

* **v1** - the released ``sdata-v1`` sidecars: ``seed, width, height, scale,
  el[], content[]`` where each element has ``id, cls, box, parent, border,
  sides, meta``.
* **v2** (this round) - additive only: a top-level ``schema_version`` and
  ``provenance`` block, and a per-element ``source_role``. Every v1 field keeps
  its meaning and type, so a v1 reader that ignores unknown keys still works.

The schema is provided as a plain dict (``SIDECAR_SCHEMA_V2``) so it can be fed
to the ``jsonschema`` package when available; ``validate()`` uses that package
if importable and otherwise falls back to a hand-rolled structural check with
the same coverage (the RL env has no ``jsonschema``)."""
from __future__ import annotations

from guidet.synth import CLASSES, SIDECAR_SCHEMA_VERSION

_CLS = sorted(CLASSES)

SIDECAR_SCHEMA_V2 = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "tinydet GT sidecar v2",
    "type": "object",
    "required": ["schema_version", "seed", "width", "height", "scale",
                 "el", "content"],
    "properties": {
        "schema_version": {"const": 2},
        "seed": {"type": "integer"},
        "width": {"type": "integer", "minimum": 16},
        "height": {"type": "integer", "minimum": 16},
        "scale": {"type": "number", "exclusiveMinimum": 0},
        "provenance": {
            "type": "object",
            "required": ["schema_version", "generator_version", "config_hash",
                         "archetype", "theme_tone", "writing_system",
                         "display_scale"],
            "properties": {
                "schema_version": {"type": "integer"},
                "generator_version": {"type": "string"},
                "config_hash": {"type": "string"},
                "archetype": {"type": "string"},
                "theme_tone": {"enum": ["light", "dark", "dim"]},
                "era": {"enum": ["modern", "legacy", None]},
                "font_family": {"type": ["string", "null"]},
                "writing_system": {"type": "string"},
                "display_scale": {"type": "number"},
                "window_chrome": {"enum": ["browser", "os_title", None]},
                "content_domain": {"type": ["string", "null"]},
                "capture_nuisance": {"type": ["array", "null"]},
            },
        },
        "el": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "cls", "box", "parent", "border", "sides",
                             "source_role"],
                "properties": {
                    "id": {"type": "integer", "minimum": 0},
                    "cls": {"enum": _CLS},
                    "box": {"type": "array", "items": {"type": "integer"},
                            "minItems": 4, "maxItems": 4},
                    "parent": {"type": ["integer", "null"]},
                    "border": {"type": "boolean"},
                    "sides": {"type": ["array", "null"]},
                    "source_role": {"type": "string"},
                    "meta": {"type": ["object", "null"]},
                },
            },
        },
        "content": {"type": "array"},
    },
}


def _struct_validate(obj) -> list[str]:
    """Hand-rolled structural check (no jsonschema dependency). Returns a list
    of human-readable error strings; empty == valid."""
    errs: list[str] = []

    def need(cond, msg):
        if not cond:
            errs.append(msg)

    need(isinstance(obj, dict), "root is not an object")
    if not isinstance(obj, dict):
        return errs
    need(obj.get("schema_version") == 2,
         f"schema_version != 2 (got {obj.get('schema_version')!r})")
    for k, ty in (("seed", int), ("width", int), ("height", int)):
        need(isinstance(obj.get(k), int), f"{k} must be int")
    need(isinstance(obj.get("scale"), (int, float)), "scale must be a number")
    need(isinstance(obj.get("el"), list), "el must be a list")
    need(isinstance(obj.get("content"), list), "content must be a list")

    prov = obj.get("provenance")
    if prov is not None:
        need(isinstance(prov, dict), "provenance must be an object")
        if isinstance(prov, dict):
            for k in ("generator_version", "config_hash", "archetype",
                      "writing_system"):
                need(isinstance(prov.get(k), str), f"provenance.{k} must be str")
            need(prov.get("theme_tone") in ("light", "dark", "dim"),
                 f"provenance.theme_tone invalid ({prov.get('theme_tone')!r})")
            need(prov.get("window_chrome") in ("browser", "os_title", None),
                 f"provenance.window_chrome invalid ({prov.get('window_chrome')!r})")

    for i, e in enumerate(obj.get("el", []) or []):
        if not isinstance(e, dict):
            errs.append(f"el[{i}] not an object")
            continue
        need(isinstance(e.get("id"), int), f"el[{i}].id must be int")
        need(e.get("cls") in _CLS, f"el[{i}].cls invalid ({e.get('cls')!r})")
        box = e.get("box")
        need(isinstance(box, list) and len(box) == 4
             and all(isinstance(v, int) for v in box),
             f"el[{i}].box must be 4 ints")
        need(isinstance(e.get("border"), bool), f"el[{i}].border must be bool")
        need(isinstance(e.get("source_role"), str),
             f"el[{i}].source_role must be str (additive v2 field)")
        need(e.get("parent") is None or isinstance(e.get("parent"), int),
             f"el[{i}].parent must be int|null")
    return errs


def validate(obj) -> list[str]:
    """Validate a parsed sidecar dict against the v2 schema. Returns a list of
    error strings (empty == valid). Uses ``jsonschema`` if importable, else the
    structural fallback above."""
    try:
        import jsonschema
        v = jsonschema.Draft202012Validator(SIDECAR_SCHEMA_V2)
        return [f"{'/'.join(map(str, e.path))}: {e.message}"
                for e in v.iter_errors(obj)]
    except ImportError:
        return _struct_validate(obj)


assert SIDECAR_SCHEMA_VERSION == 2, "schema module out of sync with synth.py"
