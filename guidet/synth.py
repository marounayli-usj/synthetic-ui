"""Synthetic GUI screenshot generator with pixel-perfect labels.

Every element is placed and painted by this code, so its class, box, parent,
and whether its border was actually drawn are known exactly: labels are a side
effect of rendering, never an annotation step.

Conventions
-----------
* Boxes are ``(x0, y0, x1, y1)`` in full-resolution pixels, ``x1``/``y1``
  exclusive.
* ``GT.el`` holds element dicts; ``GT.content`` holds "ink" boxes (text lines,
  icons, slider parts) that feed the content mask.
* ``border=True`` means the element's full rectangle boundary is visually
  drawn (outline, or fill differing from its surroundings). Edge/corner
  supervision uses only these elements.
* ``sides=(top, right, bottom, left)`` on a ``border=False`` element marks a
  *partially* drawn boundary (Material underline inputs, active-tab
  indicators, list-row separators). Only the drawn sides get edge
  supervision; no corners. Everything else is found via the content mask.
* Diversity knobs are sampled once per screen on ``Theme`` (tone, fonts,
  locale, density, widget-state priors, DPI ``scale``), so screens are
  internally coherent the way real apps are.
* DPI diversity = re-rendering with ``scale`` (all metrics multiplied before
  painting). Images are NEVER resampled; anti-aliased shape sprites are drawn
  supersampled and reduced by an exact integer factor before pasting, which
  reproduces real-compositor arcs without touching canvas geometry.
"""
from __future__ import annotations

import colorsys
import hashlib
import io
import math
import random
import re

from PIL import Image, ImageDraw, ImageEnhance, ImageFont, features

from . import corpus, phrases

CLASSES = [
    "navbar", "panel", "button", "input", "dropdown", "checkbox",
    "radio", "toggle", "slider", "progress", "label", "icon", "image",
]
CLS_INDEX = {c: i for i, c in enumerate(CLASSES)}


# ------------------------------------------------------------------ fonts ---
# (regular, bold) path pairs across distros; the pool keeps every pair that
# loads. Text metrics are part of the training distribution, so there is no
# silent bitmap-font fallback: failing loudly beats poisoned data.
FONT_CANDIDATES = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/TTF/DejaVuSans.ttf",
     "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/noto/NotoSans-Regular.ttf",
     "/usr/share/fonts/noto/NotoSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
     "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
    ("/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
     "/usr/share/fonts/liberation/LiberationSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
     "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ("/usr/share/fonts/TTF/LiberationSans-Regular.ttf",
     "/usr/share/fonts/TTF/LiberationSans-Bold.ttf"),
    ("/usr/share/fonts/gnu-free/FreeSans.otf",
     "/usr/share/fonts/gnu-free/FreeSansBold.otf"),
    ("/usr/share/fonts/opentype/freefont/FreeSans.otf",
     "/usr/share/fonts/opentype/freefont/FreeSansBold.otf"),
    ("/usr/share/fonts/gsfonts/NimbusSans-Regular.otf",
     "/usr/share/fonts/gsfonts/NimbusSans-Bold.otf"),
    ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
]

SCRIPT_FONT_CANDIDATES = {
    "cjk": [
        ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
         "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    ],
    "arabic": [
        ("/usr/share/fonts/noto/NotoSansArabic-Regular.ttf",
         "/usr/share/fonts/noto/NotoSansArabic-Bold.ttf"),
        ("/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
         "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf"),
    ],
    "hebrew": [
        ("/usr/share/fonts/noto/NotoSansHebrew-Regular.ttf",
         "/usr/share/fonts/noto/NotoSansHebrew-Bold.ttf"),
        ("/usr/share/fonts/truetype/noto/NotoSansHebrew-Regular.ttf",
         "/usr/share/fonts/truetype/noto/NotoSansHebrew-Bold.ttf"),
    ],
}


def _probe(pairs):
    out, seen = [], set()
    for reg, bold in pairs:
        key = (reg.rsplit("/", 1)[-1], bold.rsplit("/", 1)[-1])
        if key in seen:
            continue
        try:
            ImageFont.truetype(reg, 14)
            ImageFont.truetype(bold, 14)
            out.append((reg, bold))
            seen.add(key)
        except OSError:
            continue
    return out


FONT_POOL = _probe(FONT_CANDIDATES)
if not FONT_POOL:
    raise RuntimeError(
        "guidet.synth: no usable TrueType font found on this system. "
        "Install DejaVu Sans, Noto Sans, Liberation Sans, FreeSans or "
        "Nimbus Sans (see synth.FONT_CANDIDATES for the probed paths).")

_RAQM = features.check("raqm")
# Arabic/Hebrew locales are switched off for now (user request, 2026-06-11);
# flip RTL_ENABLED to bring them back. All RTL code paths stay intact.
RTL_ENABLED = False
SCRIPT_FONTS = {k: _probe(v) for k, v in SCRIPT_FONT_CANDIDATES.items()}
if not _RAQM or not RTL_ENABLED:
    # RTL needs raqm for bidi + shaping; render LTR scripts only
    SCRIPT_FONTS["arabic"] = []
    SCRIPT_FONTS["hebrew"] = []

# families known to cover Cyrillic and Greek (Nimbus/Arial coverage is spotty)
_WIDE_LATIN = ("DejaVu", "NotoSans-", "Liberation", "FreeSans")

# ------------------------------------------------------------- icon fonts ---
# Real icon fonts (probed at import like FONT_CANDIDATES) give pixel-true
# glyph iconography. Codepoints are per-family; each candidate carries its
# own curated list of ~64 common UI glyphs, filtered to what the host font
# actually covers. No font -> ICON_FONT_PATH None and the hand-drawn set is
# used for every icon (same behavior as before).
_FA_GLYPHS = [  # Font Awesome (Free/Solid; classic codepoints)
    0xf002, 0xf004, 0xf005, 0xf007, 0xf00c, 0xf00d, 0xf013, 0xf015,
    0xf017, 0xf019, 0xf01c, 0xf021, 0xf023, 0xf02b, 0xf02e, 0xf02f,
    0xf030, 0xf03a, 0xf03e, 0xf04b, 0xf04c, 0xf053, 0xf054, 0xf055,
    0xf057, 0xf058, 0xf059, 0xf05a, 0xf061, 0xf062, 0xf063, 0xf064,
    0xf065, 0xf067, 0xf068, 0xf06e, 0xf070, 0xf071, 0xf073, 0xf075,
    0xf07b, 0xf07c, 0xf080, 0xf084, 0xf093, 0xf095, 0xf0ac, 0xf0ad,
    0xf0b0, 0xf0c1, 0xf0c5, 0xf0c6, 0xf0c7, 0xf0c9, 0xf0ce, 0xf0e0,
    0xf0e7, 0xf0f3, 0xf121, 0xf141, 0xf142, 0xf15b, 0xf1d8, 0xf2ed,
]
_MI_GLYPHS = [  # Material Icons / Material Symbols (e-range codepoints)
    0xe145, 0xe152, 0xe157, 0xe158, 0xe15b, 0xe161, 0xe163, 0xe164,
    0xe226, 0xe24d, 0xe26b, 0xe2bd, 0xe2c3, 0xe2c4, 0xe2c6, 0xe2c7,
    0xe3c9, 0xe410, 0xe5c4, 0xe5c8, 0xe5ca, 0xe5cb, 0xe5cc, 0xe5cd,
    0xe5ce, 0xe5cf, 0xe5d2, 0xe5d3, 0xe5d4, 0xe5d5, 0xe627, 0xe80d,
    0xe838, 0xe868, 0xe86f, 0xe870, 0xe871, 0xe872, 0xe877, 0xe878,
    0xe87d, 0xe887, 0xe88a, 0xe88e, 0xe897, 0xe8ad, 0xe8b5, 0xe8b6,
    0xe8b8, 0xe8cc, 0xe8e5, 0xe8f4, 0xe8f5, 0xe002, 0xe029, 0xe034,
    0xe037, 0xe047, 0xe04b, 0xe050, 0xe0cd, 0xe7ef, 0xe7f4, 0xe7fd,
]
ICON_FONT_CANDIDATES = [
    ("/usr/share/fonts/OTF/Font Awesome 7 Free-Solid-900.otf", _FA_GLYPHS),
    ("/usr/share/fonts/OTF/Font Awesome 6 Free-Solid-900.otf", _FA_GLYPHS),
    ("/usr/share/fonts/opentype/font-awesome/FontAwesome6Free-Solid-900.otf",
     _FA_GLYPHS),
    ("/usr/share/fonts/truetype/font-awesome/fontawesome-webfont.ttf",
     _FA_GLYPHS),
    ("/usr/share/fonts/fonts-font-awesome/fontawesome-webfont.ttf",
     _FA_GLYPHS),
    ("/usr/share/fonts/TTF/MaterialIcons-Regular.ttf", _MI_GLYPHS),
    ("/usr/share/fonts/truetype/material-design-icons/MaterialIcons-Regular.ttf",
     _MI_GLYPHS),
    ("/usr/share/fonts/material-symbols/MaterialSymbolsOutlined.ttf",
     _MI_GLYPHS),
]


def _probe_icon_font():
    for path, cps in ICON_FONT_CANDIDATES:
        try:
            f = ImageFont.truetype(path, 16)
        except OSError:
            continue
        good = []
        for cp in cps:
            try:
                bb = f.getbbox(chr(cp))
            except Exception:
                continue
            if bb and bb[2] > bb[0] and bb[3] > bb[1]:
                good.append(cp)
        if len(good) >= 20:  # enough coverage to be worth sampling from
            return path, good
    return None, []


ICON_FONT_PATH, ICON_GLYPHS = _probe_icon_font()

# ------------------------------------------------------------- mono fonts ---
# Monospace pool for the terminal archetype, probed like FONT_CANDIDATES.
# Empty pool -> compose_terminal falls back to the screen's regular family
# (still a real TrueType font, never a bitmap fallback).
MONO_FONT_CANDIDATES = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    ("/usr/share/fonts/TTF/DejaVuSansMono.ttf",
     "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf"),
    ("/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
     "/usr/share/fonts/noto/NotoSansMono-Bold.ttf"),
    ("/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
     "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf"),
    ("/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
     "/usr/share/fonts/liberation/LiberationMono-Bold.ttf"),
    ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
     "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
    ("/usr/share/fonts/TTF/LiberationMono-Regular.ttf",
     "/usr/share/fonts/TTF/LiberationMono-Bold.ttf"),
    ("/usr/share/fonts/TTF/Hack-Regular.ttf",
     "/usr/share/fonts/TTF/Hack-Bold.ttf"),
    ("/usr/share/fonts/gsfonts/NimbusMonoPS-Regular.otf",
     "/usr/share/fonts/gsfonts/NimbusMonoPS-Bold.otf"),
]
MONO_POOL = _probe(MONO_FONT_CANDIDATES)


def _icon_font(size: int):
    key = (ICON_FONT_PATH, size)
    f = _FONT_CACHE.get(key)
    if f is None:
        f = _FONT_CACHE[key] = ImageFont.truetype(ICON_FONT_PATH, size)
    return f

_FONT_CACHE: dict = {}
_RTL_PATHS = {p for fam in (SCRIPT_FONTS["arabic"] + SCRIPT_FONTS["hebrew"])
              for p in fam}


def load_font(size: int, bold: bool = False, family=None):
    path = (family or FONT_POOL[0])[1 if bold else 0]
    key = (path, size)
    f = _FONT_CACHE.get(key)
    if f is None:
        # RAQM layout (needed for RTL shaping) is ~5x slower than BASIC;
        # only the RTL script fonts pay for it.
        eng = (ImageFont.Layout.RAQM if (path in _RTL_PATHS and _RAQM)
               else ImageFont.Layout.BASIC)
        f = _FONT_CACHE[key] = ImageFont.truetype(path, size, layout_engine=eng)
    return f


# ------------------------------------------------------------------- text ---
WORDS = ("submit cancel save delete settings profile search dashboard report "
         "user export filter apply new edit account billing security overview "
         "status active pending name email password remember details upload "
         "share invite team project task notes message inbox archive general "
         "advanced theme language privacy help recent summary total balance "
         "history alerts").split()

WORDS_BY_SCRIPT = {
    "cyrillic": ("сохранить отмена удалить настройки профиль поиск отчет "
                 "пользователь экспорт фильтр счет команда проект задача "
                 "заметки сообщение архив общие тема язык помощь итог баланс "
                 "история счета доступ безопасность обзор статус имя пароль").split(),
    "greek": ("αποθήκευση ακύρωση διαγραφή ρυθμίσεις προφίλ αναζήτηση χρήστης "
              "ομάδα έργο μήνυμα θέμα γλώσσα βοήθεια σύνολο ιστορικό λογαριασμός "
              "κατάσταση όνομα κωδικός ασφάλεια").split(),
    "hebrew": ("שמור ביטול מחק הגדרות פרופיל חיפוש משתמש צוות פרויקט הודעה "
               "נושא שפה עזרה סיכום היסטוריה חשבון סטטוס שם סיסמה אבטחה "
               "דוח ייצוא סינון חשבונית צפייה").split(),
    "arabic": ("حفظ إلغاء حذف إعدادات ملف بحث مستخدم فريق مشروع رسالة موضوع "
               "لغة مساعدة ملخص سجل حساب تصدير تصفية حالة اسم كلمة أمان "
               "تقرير فاتورة عرض").split(),
    "cjk": ("保存 取消 删除 设置 资料 搜索 用户 团队 项目 任务 消息 主题 语言 "
            "帮助 摘要 历史 账户 导出 筛选 应用 状态 名称 密码 安全 报告").split(),
}
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def _script_of(s: str):
    for ch in s:
        o = ord(ch)
        if 0x0590 <= o <= 0x05FF:
            return "hebrew"
        if 0x0600 <= o <= 0x06FF:
            return "arabic"
        if 0x3000 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF:
            return "cjk"
    return None


def num_token(t=None) -> str:
    """Numeric/date/price token. With a Theme, prices use the screen World's
    currency and dates fall inside its date window (per-screen coherence)."""
    cur = t.world["currency"] if t is not None else "$"
    r = random.random()
    if r < .40:
        return f"{random.randint(0, 99999):,}"
    if r < .60:
        return f"{cur}{random.uniform(1, 9000):,.2f}"
    if r < .75:
        return f"{random.randint(0, 100)}%"
    if t is not None:
        y, mo = t.world["year"], random.randint(t.world["m0"], t.world["m1"])
    else:
        y, mo = random.randint(2019, 2026), random.randint(1, 12)
    dd = random.randint(1, 28)
    return random.choice([f"{y:04d}-{mo:02d}-{dd:02d}",
                          f"{MONTHS[mo - 1]} {dd}, {y}",
                          f"{random.randint(0, 23):02d}:{random.randint(0, 59):02d}"])


def _token(t) -> str:
    if random.random() < t.word_p:
        return random.choice(t.words)
    r = random.random()
    if r < .55:
        return num_token(t)
    if r < .70:
        return world_email(t)  # emails resolve to the World's org domain
    if r < .88:
        return (f"v{random.randint(0, 9)}.{random.randint(0, 20)}"
                f".{random.randint(0, 9)}")
    return f"#{random.randint(0, 9999):04d}"


def words(t, n: int, cap: bool = True) -> str:
    s = " ".join(_token(t) for _ in range(n))
    if t.casing == "caps":
        return s.upper()
    if t.casing == "title":
        return s.title()
    return (s[:1].upper() + s[1:]) if (cap and s) else s


PHRASE_P = .65   # chance a contextual string comes from the phrase banks
CORPUS_P = .80   # chance a corpus-covered context draws from the corpus
GENERIC_MIX_P = .30  # EN screens: mix generic.json into the domain corpus

# contexts whose strings must keep their authored casing (identifiers,
# paths, URLs) or read wrong in CAPS themes (chat is casual speech; menu
# bars and status tokens are never caps-styled in real software)
_NO_RECASE = ("file", "code", "url", "chat", "menu", "status")

# phrase() context -> corpus string category. Contexts absent here
# (nav/product/kpi/menu/status/consent and the Latin-only file/code/url)
# keep the phrases.py banks + token sampler exactly as before.
_CORPUS_CAT = {
    "button": "buttons", "heading": "headings", "settings": "settings_rows",
    "placeholder": "placeholders", "chat": "chat",
    "error_empty": "errors_empty", "table_header": "table_headers",
    "cell": "cell_values", "body": "body", "notification": "notifications",
}

# numeric-friendly contexts keep raw numbers/dates in the mix even when the
# corpus covers them (a real Status/Amount cell is often just a number)
_NUMERIC_CTX = {"cell": .14}

_SLOT_RE = re.compile(r"\{(name|org|product|project|num|date|email)\}")


def world_email(t, person: str | None = None) -> str:
    """name-derived local part @ the World's org email domain. Non-ASCII
    names (RU/EL worlds) fall back to a Latin stem - real software shows
    Latin addresses regardless of UI locale."""
    person = person or random.choice(t.world["people"])
    parts = person.lower().split()
    first = corpus._ascii_slug(parts[0])
    last = corpus._ascii_slug(parts[-1]) if len(parts) > 1 else ""
    forms = [f for f in (first, f"{first}.{last}" if first and last else "",
                         (first[:1] + last) if first and last else "")
             if f]
    local = random.choice(forms) if forms else random.choice(
        corpus._LATIN_STEMS)
    return f"{local}@{t.world['email_domain']}"


def _fill_slot(t, slot: str) -> str:
    w = t.world
    if slot == "name":
        return random.choice(w["people"])
    if slot == "org":
        return w["org"]
    if slot == "product":
        return random.choice(w["products"])
    if slot == "project":
        return random.choice(w["projects"])
    if slot == "num":  # magnitude variety; thousands get separators
        r = random.random()
        if r < .45:
            return str(random.randint(2, 99))
        if r < .80:
            return str(random.randint(100, 999))
        return f"{random.randint(1000, 99999):,}"
    if slot == "date":  # formatted inside the World's year+month window
        mo = random.randint(w["m0"], w["m1"])
        dd = random.randint(1, 28)
        return random.choice([f"{MONTHS[mo - 1]} {dd}",
                              f"{MONTHS[mo - 1]} {dd}, {w['year']}",
                              f"{w['year']:04d}-{mo:02d}-{dd:02d}"])
    return world_email(t)  # slot == "email"


def fill_slots(t, s: str) -> str:
    """Resolve every entity slot in a corpus string from the screen World.
    The result never contains '{' (the validator only admits known slots)."""
    if "{" not in s:
        return s
    return _SLOT_RE.sub(lambda m: _fill_slot(t, m.group(1)), s)


def _corpus_string(t, cat: str) -> str | None:
    """One slot-filled corpus string for category ``cat`` from the screen's
    World domain (EN screens mix in generic.json at ~30%; RU/EL worlds are
    already the localized generic corpus)."""
    pool = t.world["strings"].get(cat)
    if (t.locale == "latin" and random.random() < GENERIC_MIX_P):
        pool = corpus.GENERIC["strings"].get(cat) or pool
    if not pool:
        return None
    return fill_slots(t, random.choice(pool))


def phrase(t, ctx: str, n: int = 2, cap: bool = True) -> str:
    """Realistic UI string for context ``ctx``. Corpus-covered contexts draw
    a slot-filled World-domain string with probability ``CORPUS_P``; the
    fallback chain is the static phrases.py bank (``PHRASE_P``) then the
    token sampler (numbers/dates/emails stay in the mix). Non-Latin locales
    use their localized corpus/banks where the category exists (file names /
    code / URLs realistically stay Latin)."""
    cat = _CORPUS_CAT.get(ctx)
    if cat is not None:
        p_num = _NUMERIC_CTX.get(ctx, 0.0)
        if p_num and random.random() < p_num:
            return num_token(t)
        if random.random() < CORPUS_P:
            s = _corpus_string(t, cat)
            if s is not None:
                if t.casing == "caps" and ctx not in _NO_RECASE:
                    s = s.upper()
                return s
    bank = phrases.BANKS.get(t.locale, {})
    lst = bank.get(ctx) or phrases.BANKS["latin"].get(ctx)
    if lst is not None and random.random() < PHRASE_P:
        s = random.choice(lst)
        if t.casing == "caps" and ctx not in _NO_RECASE:
            s = s.upper()
        return s
    return words(t, n, cap)


def paragraph_lines(t, font, maxw: float, n_sentences: int | None = None):
    """Proper paragraph text: 2-4 same-domain ``body`` sentences, slot-
    filled, joined and GREEDILY line-wrapped to ``maxw`` by measured width
    (``font.getlength``). Returns the list of line strings; each line is
    drawn as its own label (>= px(6) line gap - the blob-separation rule),
    with meta['text'] = that line's exact drawn string."""
    if maxw <= 0:
        return []
    pool = t.world["strings"].get("body")
    if not pool:
        return []
    n = n_sentences if n_sentences is not None else random.randint(2, 4)
    text = " ".join(fill_slots(t, random.choice(pool)) for _ in range(n))
    lines, cur = [], ""
    for wd in text.split():
        cand = f"{cur} {wd}" if cur else wd
        if not cur or font.getlength(cand) <= maxw:
            cur = cand
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines


def fit_text(font, s: str, maxw: float, direction=None) -> str:
    if font.getlength(s, direction=direction) <= maxw:
        return s
    ell = "…" if (random.random() < .5 and _script_of(s) is None) else ""
    room = maxw - (font.getlength(ell) if ell else 0)
    while s and font.getlength(s, direction=direction) > room:
        s = s[:-1]
    s = s.rstrip()
    return (s + ell) if s else ""


# ----------------------------------------------------------------- colors ---
def hsl(h: float, s: float, l: float):
    r, g, b = colorsys.hls_to_rgb((h % 360) / 360.0,
                                  max(0.0, min(1.0, l)),
                                  max(0.0, min(1.0, s)))
    return (int(r * 255), int(g * 255), int(b * 255))


def mix(c1, c2, a: float):
    return tuple(int(a * x + (1 - a) * y) for x, y in zip(c1, c2))


VIS_DELTA = 8  # min max-channel RGB delta for a fill step to read as a boundary


def visible(c1, c2) -> bool:
    """Whether two painted colors are distinguishable enough to constitute a
    visually drawn boundary. Guards must always compare the ACTUAL painted
    color against the ACTUAL surround it lands on, never theme constants - 
    a border=True element with an invisible boundary fabricates corner/edge
    supervision (invariant 4)."""
    return max(abs(a - b) for a, b in zip(c1, c2)) >= VIS_DELTA


# ------------------------------------------------------------------ theme ---
TONES = (("light", .55), ("dark", .30), ("dim", .15))
KINDS = ["form", "dropdown", "check", "toggle", "slider", "buttons",
         "text", "image", "progress", "chart", "divider", "well",
         "kpi", "chips", "segmented"]
KIND_BASE = {"form": 2.2, "dropdown": .9, "check": 1.0, "toggle": .8,
             "slider": .7, "buttons": 1.2, "text": 1.8, "image": .8,
             "progress": .6, "chart": .7, "divider": .6, "well": .5,
             "kpi": .7, "chips": .5, "segmented": .4}
BTN_STYLES = ["primary", "secondary", "ghost", "tonal"]


class Theme:
    """One coherent visual theme per screen (the way real apps are styled).

    ``scale`` is the DPI knob from DESIGN.md: every metric (fonts, paddings,
    widget sizes, border widths) is multiplied through :meth:`px` before
    anything is painted, so a scale-2 screen is a true re-render, never a
    resampled image.
    """

    def __init__(self, force_dark: bool | None = None, scale: float = 1.0,
                 force_era: str | None = None):
        self.scale = float(scale)
        # era knob: 'legacy' = classic enterprise chrome (square corners,
        # two-tone bevel boundaries, grey desaturated palette, dense metrics,
        # menubar/toolbar-heavy archetype chrome). force_era is a test hook.
        self.era = force_era or ("legacy" if random.random() < .15
                                 else "modern")
        self.bevel_w = max(1, round(random.choice([1, 1, 2]) * self.scale))
        if force_dark is not None:
            self.tone = "dark" if force_dark else "light"
        elif self.era == "legacy":
            self.tone = "light"  # classic enterprise grey
        else:
            self.tone = random.choices([n for n, _ in TONES],
                                       [w for _, w in TONES])[0]
        self.dark = self.tone != "light"
        h = random.uniform(0, 360)

        if self.era == "legacy" and not self.dark:
            # desaturated grey family (#d8d4cc-ish), sunken white fields
            L = dict(bg=random.uniform(.78, .88),
                     surface=random.uniform(.80, .90),
                     surface2=random.uniform(.70, .79),
                     field=random.uniform(.93, 1.0),
                     text=random.uniform(.05, .18),
                     muted=random.uniform(.35, .50))
            sat = dict(bg=random.uniform(.02, .10),
                       surface=random.uniform(.02, .08),
                       surface2=.05, field=.03, text=.06, muted=.05,
                       border=.05)
        elif self.tone == "light":
            L = dict(bg=random.uniform(.90, .97),
                     surface=random.uniform(.955, 1.0),
                     surface2=random.uniform(.86, .93),
                     field=random.uniform(.96, 1.0),
                     text=random.uniform(.10, .20),
                     muted=random.uniform(.38, .55))
            sat = dict(bg=random.uniform(.08, .30), surface=random.uniform(.05, .25),
                       surface2=.15, field=.20, text=.15, muted=.08, border=.10)
        elif self.tone == "dark":
            L = dict(bg=random.uniform(.06, .12),
                     surface=random.uniform(.12, .19),
                     surface2=random.uniform(.22, .30),
                     field=random.uniform(.18, .24),
                     text=random.uniform(.88, .95),
                     muted=random.uniform(.52, .68))
            sat = dict(bg=.12, surface=.10, surface2=.10, field=.10,
                       text=.08, muted=.06, border=.08)
        else:  # dim (GitHub-dim / IDE-style mid-tones)
            base = random.uniform(.16, .30)
            L = dict(bg=base, surface=base + random.uniform(.04, .08),
                     surface2=base + random.uniform(.10, .16),
                     field=base + random.uniform(.02, .06),
                     text=random.uniform(.86, .94),
                     muted=random.uniform(.55, .70))
            sat = dict(bg=.10, surface=.09, surface2=.09, field=.09,
                       text=.08, muted=.06, border=.08)

        # border hairline must contrast with both fills it commonly outlines
        for _ in range(12):
            lo, hi = ((.40, .62) if self.era == "legacy"
                      and self.tone == "light" else
                      (.68, .88) if self.tone == "light" else
                      (.24, .45) if self.tone == "dark" else
                      (L["surface"] + .06, L["surface"] + .24))
            Lb = random.uniform(lo, hi)
            if abs(Lb - L["surface"]) >= .03 and abs(Lb - L["field"]) >= .03:
                break
        else:
            Lb = L["surface"] + (-.08 if self.tone == "light" else .10)
        L["border"] = Lb

        self.L = L
        self.bg = hsl(h, sat["bg"], L["bg"])
        self.surface = hsl(h, sat["surface"], L["surface"])
        self.surface2 = hsl(h, sat["surface2"], L["surface2"])
        self.field = hsl(h, sat["field"], L["field"])
        self.text = hsl(h, sat["text"], L["text"])
        self.muted = hsl(h, sat["muted"], L["muted"])
        self.border = hsl(h, sat["border"], L["border"])

        ah = (h + random.choice([0, 150, 180, 210])) % 360
        La = (random.uniform(.28, .45) if self.era == "legacy"
              and not self.dark else  # deep navy/teal selection colors
              random.uniform(.50, .62) if self.dark
              else random.uniform(.38, .55))
        self.accent = hsl(ah, random.uniform(.45, .85), La)
        self.accent_text = hsl(ah, .30, .98)
        self.L["accent"] = La
        a2h = random.choice([5, 30, 130]) + random.uniform(-8, 8)
        self.accent2 = hsl(a2h, random.uniform(.55, .80), La)

        # metrics (everything through px = the DPI re-render knob)
        self.bw = max(1, round(random.choice([1, 1, 1, 2]) * self.scale))
        pbw = random.choice([0, 1, 1])
        self.panel_bw = max(1, round(pbw * self.scale)) if pbw else 0
        self.radius = self.px(random.choice([0, 3, 6, 10, 14]))
        self.radius_btn = (9999 if random.random() < .12
                           else self.px(random.choice([0, 2, 4, 6, 8, 12])))
        self.radius_field = self.px(random.choice([0, 2, 4, 6, 8]))
        self.pad = self.px(random.choice([10, 14, 18]))
        self.gap = self.px(random.choice([8, 10, 14]))
        if self.era == "legacy":  # square corners, dense metrics
            self.radius = self.radius_btn = self.radius_field = 0
            self.pad = self.px(random.choice([6, 8, 10]))
            self.gap = self.px(random.choice([4, 6, 8]))

        # fonts: one family pair per screen, roles derived from it
        self.family = random.choice(FONT_POOL)
        self.fs = self.px(random.randint(10, 13) if self.era == "legacy"
                          else random.randint(11, 16))
        self.fs_sm = max(8, self.fs - self.px(2))
        self.fs_h = self.fs + self.px(random.choice([2, 3, 4, 6]))
        self.fs_d = self.fs + self.px(random.choice([8, 12, 16]))  # KPI stats
        self.heading_bold = random.random() < .8
        self.button_bold = random.random() < .6
        self.font = load_font(self.fs, False, self.family)
        self.font_b = load_font(self.fs, True, self.family)
        self.font_sm = load_font(self.fs_sm, False, self.family)
        self.font_h = load_font(self.fs_h, self.heading_bold, self.family)

        # locale: per-screen script; numbers/dates stay Latin everywhere
        locs = [("latin", .80), ("cyrillic", .05), ("greek", .02)]
        for k, wt in (("cjk", .08), ("arabic", .05), ("hebrew", .04)):
            if SCRIPT_FONTS[k]:
                locs.append((k, wt))
        self.locale = random.choices([n for n, _ in locs],
                                     [w for _, w in locs])[0]
        if (self.locale in ("cyrillic", "greek")
                and not any(k in self.family[0] for k in _WIDE_LATIN)):
            self.locale = "latin"
        self.words = WORDS_BY_SCRIPT.get(self.locale, WORDS)
        self.rtl = self.locale in ("arabic", "hebrew")
        self.script_family = (random.choice(SCRIPT_FONTS[self.locale])
                              if SCRIPT_FONTS.get(self.locale) else None)
        self.casing = ("sentence" if self.locale in ("arabic", "hebrew", "cjk")
                       else random.choices(["sentence", "title", "caps"],
                                           [.62, .25, .13])[0])
        self.word_p = random.uniform(.55, .85)

        # per-screen widget-state priors and style regimes
        self.checked_p = random.betavariate(2, 2)
        self.on_p = random.betavariate(2, 2)
        self.btn_w = {s: random.expovariate(1.0) + .08 for s in BTN_STYLES}
        self.btn_w["primary"] += .6
        if self.era == "legacy":  # bevel-face buttons dominate
            self.btn_w["ghost"] *= .2
            self.btn_w["tonal"] *= .3
        self.input_style = random.choices(["outline", "underline", "filled"],
                                          [.60, .20, .20])[0]
        if (self.input_style == "filled"
                and abs(self.L["field"] - self.L["surface"]) < .025):
            self.input_style = random.choice(["outline", "underline"])
        if self.era == "legacy":
            self.input_style = "outline"  # sunken-bevel fields
        self.kind_w = {k: (random.expovariate(1.0) + .05) * KIND_BASE[k]
                       for k in KINDS}
        self.fill_frac = min(1.0, random.betavariate(2, 1.2) + .15)
        self.aa = random.random() < (.2 if self.era == "legacy" else .7)
        self.grad_navbar = random.random() < .18
        # legacy: two-stop vertical gradient button faces are era-typical
        self.grad_btn = random.random() < (.45 if self.era == "legacy"
                                           else .10)
        # hand-rolled-layout imperfection: small ± offsets on card stacks,
        # list-row pitches and two-column splits (never on table/calendar
        # grids - those stay machine-aligned). GT follows the painted boxes
        # automatically because the jitter is applied before painting.
        self.sloppy = random.random() < .25

        # per-screen text World: one corpus domain + a small recurring cast
        # (people, org + derived email domain, products, projects, a date
        # window, a currency), so text reads coherent the way real apps do.
        # Provisional here; gen_screen may re-roll it for archetype affinity
        # BEFORE any text is drawn (documented random-order change, Round 5).
        self.world = corpus.sample_world(self.locale)

    def jitter(self, mag: int = 2) -> int:
        """±px(1..mag) layout offset on sloppy screens, else 0. Call sites
        must keep gaps positive so jitter never makes siblings overlap."""
        if not self.sloppy:
            return 0
        return random.choice([-1, 1]) * self.px(random.randint(1, mag))

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.scale))) if v else 0

    def sample_frac(self) -> float:
        r = random.random()
        if r < .05:
            return 0.0
        if r < .10:
            return 1.0
        return random.uniform(.10, .95)

    def font_for(self, s: str, role: str = "body"):
        fam = self.family
        if self.script_family and _script_of(s) == self.locale:
            fam = self.script_family
        size, bold = {"body": (self.fs, False), "bold": (self.fs, True),
                      "small": (self.fs_sm, False),
                      "heading": (self.fs_h, self.heading_bold),
                      "display": (self.fs_d, True),
                      "button": (self.fs, self.button_bold)}[role]
        return load_font(size, bold, fam)

    def direction(self, s: str):
        return "rtl" if (self.rtl and _RAQM and _script_of(s)) else None


# ----------------------------------------------------------- ground truth ---
# classes whose elements are hit targets by default; rows/tabs/menu items
# register as 'button' so they inherit True. Widgets can override via meta=.
INTERACTIVE_CLASSES = {"button", "input", "dropdown", "checkbox", "radio",
                       "toggle", "slider"}


class GT:
    def __init__(self):
        self.el: list[dict] = []       # id, cls, box, parent, border, sides, meta
        self.content: list[tuple] = []  # ink boxes feeding the content mask

    def add(self, cls: str, box, parent, border: bool, sides=None,
            meta=None, source_role: str | None = None) -> int:
        """Single registration point for every widget. ``meta`` is SIDECAR-ONLY
        enrichment for automation/accessibility consumers ({'text': ...,
        'state': ..., 'interactive': ...}); labels.py and eval.py ignore it
        entirely. None is fine - a default dict with the per-class 'interactive'
        flag is always attached.

        ``source_role`` is the fine-grained widget role behind the projected
        13-class ``cls`` (e.g. a list row, tab, or menu item all project to the
        'button' class but carry distinct roles). It is SIDECAR-ONLY and
        additive: when not given it defaults to ``cls``, so the field is always
        present and the normalized labels/eval are unaffected."""
        box = tuple(int(round(v)) for v in box)
        m = dict(meta) if meta else {}
        m.setdefault("interactive", cls in INTERACTIVE_CLASSES)
        self.el.append(dict(id=len(self.el), cls=cls, box=box, parent=parent,
                            border=bool(border), sides=sides, meta=m,
                            source_role=source_role or cls))
        return len(self.el) - 1

    def ink(self, box) -> None:
        if box is None:
            return
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        if x1 > x0 and y1 > y0:
            self.content.append((x0, y0, x1, y1))


# -------------------------------------------------------------- primitives --
_SS = 4                    # supersampling factor for anti-aliased sprites
_AA_MAX_AREA = 160 * 160   # widgets only; big panels keep aliased arcs


def _aa_paste(d, box, color, paint) -> None:
    """Draw a shape into a 4x supersampled L mask, reduce by exactly _SS and
    paste flat color through it. The canvas itself is never resampled."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return
    m = Image.new("L", (w * _SS, h * _SS), 0)
    paint(ImageDraw.Draw(m), w * _SS, h * _SS)
    m = m.resize((w, h), Image.BOX)
    d.img.paste(color, (x0, y0, x1, y1), m)


def ellipse(d, t, box, fill=None, outline=None, width: int = 1) -> None:
    # boxes are exclusive; PIL primitives are inclusive, hence the -1 below
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    if t.aa and (x1 - x0) * (y1 - y0) <= _AA_MAX_AREA:
        if fill is not None:
            _aa_paste(d, (x0, y0, x1, y1), fill,
                      lambda m, w, h: m.ellipse((0, 0, w - 1, h - 1), fill=255))
        if outline is not None:
            _aa_paste(d, (x0, y0, x1, y1), outline,
                      lambda m, w, h: m.ellipse((0, 0, w - 1, h - 1),
                                                outline=255, width=width * _SS))
    else:
        d.ellipse((x0, y0, x1 - 1, y1 - 1), fill=fill, outline=outline,
                  width=width)


def polygon(d, t, pts, fill) -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, y0 = int(min(xs)), int(min(ys))
    x1, y1 = int(max(xs)) + 1, int(max(ys)) + 1
    if t.aa and (x1 - x0) * (y1 - y0) <= _AA_MAX_AREA:
        _aa_paste(d, (x0, y0, x1, y1), fill,
                  lambda m, w, h: m.polygon(
                      [((px - x0) * _SS, (py - y0) * _SS) for px, py in pts],
                      fill=255))
    else:
        d.polygon(pts, fill=fill)


def line(d, t, pts, fill, width: int = 1) -> None:
    """Polyline. Axis-aligned segments stay crisp (1px edges are the signal);
    only diagonals are anti-aliased."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    diag = len(set(xs)) > 1 and len(set(ys)) > 1
    if not (t.aa and diag):
        d.line(pts, fill=fill, width=width)
        return
    pad = width + 1
    x0, y0 = int(min(xs)) - pad, int(min(ys)) - pad
    x1, y1 = int(max(xs)) + pad + 1, int(max(ys)) + pad + 1
    if (x1 - x0) * (y1 - y0) > _AA_MAX_AREA * 4:
        d.line(pts, fill=fill, width=width)
        return
    _aa_paste(d, (x0, y0, x1, y1), fill,
              lambda m, w, h: m.line(
                  [((px - x0) * _SS, (py - y0) * _SS) for px, py in pts],
                  fill=255, width=width * _SS))


def rrect(d, t, box, fill=None, outline=None, width: int = 1,
          radius: int = 4) -> None:
    # boxes are exclusive; PIL primitives are inclusive, hence the -1 below
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return
    r = max(0, min(radius, (x1 - x0) // 2, (y1 - y0) // 2))
    if t.aa and r >= 3 and (x1 - x0) * (y1 - y0) <= _AA_MAX_AREA * 2:
        if fill is not None:
            _aa_paste(d, (x0, y0, x1, y1), fill,
                      lambda m, w, h: m.rounded_rectangle(
                          (0, 0, w - 1, h - 1), radius=r * _SS, fill=255))
        if outline is not None:
            _aa_paste(d, (x0, y0, x1, y1), outline,
                      lambda m, w, h: m.rounded_rectangle(
                          (0, 0, w - 1, h - 1), radius=r * _SS,
                          outline=255, width=width * _SS))
    else:
        d.rounded_rectangle((x0, y0, x1 - 1, y1 - 1), radius=r, fill=fill,
                            outline=outline, width=width)


def bevel_rect(d, t, box, raised: bool = True, surround=None, face=None):
    """Classic two-tone 3D bevel boundary (legacy-era chrome): light top+left
    and dark bottom+right when ``raised`` (buttons, panels), swapped when
    sunken (inputs, wells). Bevels are NEVER anti-aliased - crisp 1px tones
    are the signal. Both tones are visibility-guarded against the ACTUAL
    surround; if neither can be made visible the boundary falls back to a
    plain guarded outline, so a border=True registration stays honest
    (invariant 4). Box is exclusive; paints to (x1-1, y1-1)."""
    surround = surround or t.bg
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return
    base = face if face is not None else t.surface
    hi = mix((255, 255, 255), base, .60)
    if not visible(hi, surround):
        hi = (255, 255, 255)
    lo = mix((0, 0, 0), base, .45)
    if not visible(lo, surround):
        lo = mix((0, 0, 0), base, .15)
    if not (visible(hi, surround) and visible(lo, surround)):
        # degenerate palette: drawn boundary must still be visible
        for oc in (t.border, t.muted, t.text):
            if visible(oc, surround):
                d.rectangle((x0, y0, x1 - 1, y1 - 1), outline=oc,
                            width=max(1, t.bw))
                return
    tl_c, br_c = (hi, lo) if raised else (lo, hi)
    for i in range(min(t.bevel_w, (x1 - x0) // 2, (y1 - y0) // 2)):
        d.line([(x0 + i, y0 + i), (x1 - 1 - i, y0 + i)], fill=tl_c)
        d.line([(x0 + i, y0 + i), (x0 + i, y1 - 1 - i)], fill=tl_c)
        d.line([(x0 + i, y1 - 1 - i), (x1 - 1 - i, y1 - 1 - i)], fill=br_c)
        d.line([(x1 - 1 - i, y0 + i), (x1 - 1 - i, y1 - 1 - i)], fill=br_c)


def diag_grad(d, t, box, stops, radius: int = 0) -> None:
    """Multi-stop diagonal gradient clipped to a (rounded) rect. Constructed
    art like vgrad: every pixel is computed from the exact stop colors along
    u=(x+y)/(w+h); nothing is ever resampled."""
    import numpy as np
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0 or len(stops) < 2:
        return
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    u = (xs + ys) / max(1, w + h - 2)        # 0 at TL corner, 1 at BR
    k = len(stops) - 1
    seg = np.clip((u * k).astype(np.int32), 0, k - 1)
    f = (u * k - seg)[..., None]
    s_arr = np.asarray(stops, np.float32)    # (k+1, 3)
    arr = s_arr[seg] * (1 - f) + s_arr[seg + 1] * f
    g = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"), "RGB")
    r = max(0, min(radius, w // 2, h // 2))
    if r > 0:
        mk = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mk).rounded_rectangle((0, 0, w - 1, h - 1),
                                             radius=r, fill=255)
        d.img.paste(g, (x0, y0), mk)
    else:
        d.img.paste(g, (x0, y0))


def _poster_shape(d, t, box, color, alpha: float, circle: bool) -> None:
    """Translucent AA circle/rect: flat color pasted through a partial mask
    (true compositing - overlaps deepen), supersampled only when the theme
    anti-aliases. The canvas is never resampled."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    w, h = x1 - x0, y1 - y0
    if w <= 1 or h <= 1:
        return
    lev = max(1, min(255, int(alpha * 255)))
    ss = _SS if (t.aa and circle) else 1
    m = Image.new("L", (w * ss, h * ss), 0)
    dm = ImageDraw.Draw(m)
    if circle:
        dm.ellipse((0, 0, w * ss - 1, h * ss - 1), fill=lev)
    else:
        dm.rectangle((0, 0, w * ss - 1, h * ss - 1), fill=lev)
    if ss > 1:
        m = m.resize((w, h), Image.BOX)
    d.img.paste(color, (x0, y0, x1, y1), m)


def vgrad(d, t, box, c_top, c_bot, radius: int = 0) -> None:
    """Vertical gradient fill clipped to a (rounded) rect. Constructed art,
    not a resample: a 1px column of exact stops replicated columnwise."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return
    col = Image.new("RGB", (1, h))
    cd = ImageDraw.Draw(col)
    for i in range(h):
        cd.point((0, i), fill=mix(c_bot, c_top, i / max(1, h - 1)))
    g = col.resize((w, h), Image.NEAREST)
    r = max(0, min(radius, w // 2, h // 2))
    if r > 0:
        mk = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mk).rounded_rectangle((0, 0, w - 1, h - 1),
                                             radius=r, fill=255)
        d.img.paste(g, (x0, y0), mk)
    else:
        d.img.paste(g, (x0, y0))


def draw_text(d, t, x, y, s, role="body", color=None, maxw=None):
    """Draw ``s``; RTL strings are right-aligned within ``maxw``. Returns the
    exact textbbox of what was drawn (or None if nothing fit). The exact
    drawn string (post fit/ellipsis) is stashed on ``d.last_text`` so
    callers can record it in GT meta."""
    font = t.font_for(s, role)
    dirn = t.direction(s)
    if maxw is not None:
        s = fit_text(font, s, maxw, dirn)
        if not s:
            return None
        if dirn == "rtl":
            x = x + maxw - font.getlength(s, direction=dirn)
    d.last_text = s
    d.text((x, y), s, font=font, fill=color or t.text, direction=dirn)
    return d.textbbox((x, y), s, font=font, direction=dirn)


# ----------------------------------------------------------------- widgets --
def w_label(d, t, gt, par, x, y, maxw, txt=None, role="body", color=None,
            ctx=None):
    if txt is None:
        txt = (phrase(t, ctx, random.randint(1, 4)) if ctx
               else words(t, random.randint(1, 4)))
    b = draw_text(d, t, x, y, txt, role, color or t.text, maxw)
    if b is None or b[2] <= b[0] or b[3] <= b[1]:
        return None
    gt.add("label", b, par, False, meta={"text": d.last_text})
    gt.ink(b)
    return b


ICONS = ["menu", "plus", "search", "grid", "x", "chevron_r", "chevron_d",
         "chevron_l", "dots", "bell", "user", "gear", "arrow_r", "play"]


def _icon_font_glyph(d, x, y, s, color) -> None:
    """Render a random curated icon-font glyph centered in the s x s cell.
    Glyph raster comes straight from FreeType (like all text); the canvas is
    never resampled. The glyph is shrunk if its bbox would spill the cell so
    the registered icon box stays a true bound of the painted pixels."""
    ch = chr(random.choice(ICON_GLYPHS))
    f = _icon_font(max(6, s))
    bb = f.getbbox(ch)
    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    if bw > s or bh > s:
        f = _icon_font(max(6, int(s * s / max(bw, bh))))
        bb = f.getbbox(ch)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    tx = x + (s - bw) / 2 - bb[0]
    ty = y + (s - bh) / 2 - bb[1]
    d.text((tx, ty), ch, font=f, fill=color)


def _icon_glyph(d, t, x, y, s, color, kind=None) -> None:
    # ~50% of *unspecified* icons use the real icon font when one exists;
    # semantic call sites (chevrons, play, search, dots...) stay hand-drawn.
    if kind is None and ICON_GLYPHS and random.random() < .5:
        _icon_font_glyph(d, x, y, s, color)
        return
    kind = kind or random.choice(ICONS)
    w2 = max(1, t.px(2))
    if kind == "menu":
        for i in range(3):
            yy = y + 3 + i * (s - 6) // 2
            d.line([(x + 2, yy), (x + s - 2, yy)], fill=color, width=w2)
    elif kind == "plus":
        d.line([(x + s / 2, y + 2), (x + s / 2, y + s - 2)], fill=color, width=w2)
        d.line([(x + 2, y + s / 2), (x + s - 2, y + s / 2)], fill=color, width=w2)
    elif kind == "search":
        ellipse(d, t, (x + 2, y + 2, x + s - 7, y + s - 7), outline=color, width=w2)
        line(d, t, [(x + s - 7, y + s - 7), (x + s - 2, y + s - 2)], color, w2)
    elif kind == "grid":
        k = (s - 6) // 2
        for i in range(2):
            for j in range(2):
                xx, yy = x + 2 + i * (k + 2), y + 2 + j * (k + 2)
                d.rectangle((xx, yy, xx + k, yy + k), fill=color)
    elif kind == "x":
        line(d, t, [(x + 3, y + 3), (x + s - 3, y + s - 3)], color, w2)
        line(d, t, [(x + s - 3, y + 3), (x + 3, y + s - 3)], color, w2)
    elif kind == "chevron_r":
        line(d, t, [(x + s * .35, y + s * .2), (x + s * .68, y + s * .5),
                    (x + s * .35, y + s * .8)], color, w2)
    elif kind == "chevron_d":
        line(d, t, [(x + s * .2, y + s * .35), (x + s * .5, y + s * .68),
                    (x + s * .8, y + s * .35)], color, w2)
    elif kind == "chevron_l":
        line(d, t, [(x + s * .65, y + s * .2), (x + s * .32, y + s * .5),
                    (x + s * .65, y + s * .8)], color, w2)
    elif kind == "play":
        polygon(d, t, [(x + s * .3, y + s * .2), (x + s * .85, y + s * .5),
                       (x + s * .3, y + s * .8)], color)
    elif kind == "dots":
        r = max(1, s // 8)
        for i in range(3):
            cx = x + s * (.2 + .3 * i)
            ellipse(d, t, (cx - r, y + s / 2 - r, cx + r, y + s / 2 + r),
                    fill=color)
    elif kind == "bell":
        polygon(d, t, [(x + s * .5, y + 2), (x + s * .82, y + s * .68),
                       (x + s * .18, y + s * .68)], color)
        ellipse(d, t, (x + s * .4, y + s * .7, x + s * .6, y + s * .9),
                fill=color)
    elif kind == "user":
        ellipse(d, t, (x + s * .3, y + 2, x + s * .7, y + s * .45), fill=color)
        ellipse(d, t, (x + s * .12, y + s * .52, x + s * .88, y + s * 1.15),
                fill=color)
    elif kind == "gear":
        ellipse(d, t, (x + s * .25, y + s * .25, x + s * .75, y + s * .75),
                outline=color, width=w2)
        for a in (0, 45, 90, 135):
            dx = math.cos(math.radians(a))
            dy = math.sin(math.radians(a))
            line(d, t, [(x + s / 2 + dx * s * .3, y + s / 2 + dy * s * .3),
                        (x + s / 2 + dx * s * .48, y + s / 2 + dy * s * .48)],
                 color, w2)
    else:  # arrow_r
        d.line([(x + 2, y + s / 2), (x + s - 3, y + s / 2)], fill=color, width=w2)
        line(d, t, [(x + s * .55, y + s * .25), (x + s - 2, y + s * .5),
                    (x + s * .55, y + s * .75)], color, w2)


def w_icon(d, t, gt, par, x, y, s=None, color=None, kind=None):
    s = s or t.px(18)
    _icon_glyph(d, t, x, y, s, color or t.muted, kind)
    gt.add("icon", (x, y, x + s, y + s), par, False)
    gt.ink((x, y, x + s, y + s))
    return (x, y, x + s, y + s)


def w_avatar(d, t, gt, par, x, y, s=None, initial=None):
    s = s or t.px(random.choice([24, 28, 32]))
    box = (x, y, x + s, y + s)
    ellipse(d, t, box, fill=mix(t.accent, t.surface2, random.uniform(.45, .85)))
    ch = (initial or random.choice("ABCDEFGHJKLMNPRSTW"))[:1].upper()
    f = load_font(max(8, int(s * .5)), True, t.family)
    tb = d.textbbox((0, 0), ch, font=f)
    tx = x + (s - (tb[2] - tb[0])) / 2 - tb[0]
    ty = y + (s - (tb[3] - tb[1])) / 2 - tb[1]
    d.text((tx, ty), ch, font=f, fill=t.accent_text)
    # a circle's bounding-box corners are bare surround: border=True would
    # fabricate corner peaks on empty pixels. The painted disc is ink instead.
    gt.ink(box)
    gt.add("image", box, par, False)
    return box


def w_button(d, t, gt, par, x, y, primary=None, txt=None, maxw=10 ** 6,
             style=None, surround=None):
    surround = surround or t.surface
    if style is None:
        if primary is not None:  # legacy call sites
            style = "primary" if primary else "secondary"
        else:
            style = random.choices(list(t.btn_w), list(t.btn_w.values()))[0]
    disabled = random.random() < .08
    h = t.fs + 2 * t.px(random.choice([8, 10, 12]))
    icon_only = txt is None and random.random() < .08 and maxw >= h

    font = dirn = tb0 = None
    if icon_only:
        w = h
    else:
        s0 = txt or phrase(t, "button", random.randint(1, 2))
        font = t.font_for(s0, "button")
        dirn = t.direction(s0)
        s0 = fit_text(font, s0, maxw - t.px(28), dirn) or "OK"
        tb0 = d.textbbox((0, 0), s0, font=font, direction=dirn)
        tw, th = tb0[2] - tb0[0], tb0[3] - tb0[1]
        w = min(tw + 2 * t.px(random.choice([14, 18, 22])), maxw)
        txt = s0
    box = (x, y, x + w, y + h)

    legacy_bevel = t.era == "legacy" and style != "ghost"
    fill = outline = None
    border = True
    if legacy_bevel:
        # raised-bevel face button; boundary comes from the bevel tones
        fill = (t.accent if style == "primary" and random.random() < .5
                else t.surface2)
        col = t.accent_text if fill == t.accent else t.text
    elif style == "primary":
        fill = t.accent2 if random.random() < .12 else t.accent
        col = t.accent_text
    elif style == "tonal":
        fill = mix(t.accent, t.surface, random.uniform(.12, .25))
        if not visible(fill, surround):
            fill = mix(t.accent, t.surface, .4)
        col = mix(t.accent, t.text, .55)
    elif style == "secondary":
        fill, outline, col = t.surface, t.border, t.text
        if not (visible(fill, surround) or visible(outline, surround)):
            outline = t.muted
    else:  # ghost: text only, no drawn boundary
        col = t.accent if random.random() < .6 else t.text
        border = False
    if disabled:
        col = mix(col, fill or surround, .5)
        if fill is not None:
            fill = mix(fill, t.surface, .45)
            if border and not visible(fill, surround) and outline is None:
                outline = t.muted
        if outline is not None:
            outline = mix(outline, t.surface, .4)

    # honesty guard: a border=True button must have a visible boundary against
    # its ACTUAL surround. Covers the secondary/disabled path where the outline
    # ring can collapse onto a surface2 chrome bar (fill-edge guard is not
    # enough once disabled desaturation runs). bevel buttons self-guard.
    if border and not legacy_bevel:
        fill_vis = fill is not None and visible(fill, surround)
        out_vis = outline is not None and visible(outline, surround)
        if not (fill_vis or out_vis):
            outline = next((c for c in (t.muted, t.text, t.border)
                            if visible(c, surround)), None)
            if outline is None and not fill_vis:
                border = False  # degenerate theme: no honest boundary possible

    if legacy_bevel:
        if t.grad_btn and not disabled:
            vgrad(d, t, box, mix((255, 255, 255), fill, .25), fill)
        else:
            d.rectangle((x, y, x + w - 1, y + h - 1), fill=fill)
        bevel_rect(d, t, box, raised=True, surround=surround, face=fill)
    elif fill is not None and t.grad_btn and style == "primary" \
            and not disabled:
        vgrad(d, t, box, mix((255, 255, 255), fill, .18), fill,
              radius=t.radius_btn)
    elif fill is not None or outline is not None:
        rrect(d, t, box, fill=fill, outline=outline, width=t.bw,
              radius=t.radius_btn)

    if icon_only:
        s = t.px(16)
        gx, gy = x + (w - s) // 2, y + (h - s) // 2
        col2 = col if border else (t.accent if random.random() < .5 else t.muted)
        _icon_glyph(d, t, gx, gy, s, col2)
        gt.ink((gx, gy, gx + s, gy + s))
    else:
        tw, th = tb0[2] - tb0[0], tb0[3] - tb0[1]
        tx = x + (w - tw) / 2 - tb0[0]
        ty = y + (h - th) / 2 - tb0[1]
        d.text((tx, ty), txt, font=font, fill=col, direction=dirn)
        gt.ink(d.textbbox((tx, ty), txt, font=font, direction=dirn))
    meta = {} if icon_only else {"text": txt}
    if disabled:
        meta["state"] = "disabled"
    gt.add("button", box, par, border, meta=meta)
    return box


def w_input(d, t, gt, par, x, y, w, dropdown=False, surround=None,
            style=None, state=None, txt=None):
    surround = surround or t.surface
    h = t.fs + t.px(18)
    box = (x, y, x + w, y + h)
    style = style or t.input_style
    state = state or random.choices(
        ["placeholder", "filled", "empty", "focus", "error", "disabled"],
        [.35, .38, .05, .08, .07, .07])[0]

    border, sides, registered = True, None, True
    if t.era == "legacy":
        # sunken-bevel field (classic enterprise input); boundary = bevel
        fc = (t.field if visible(t.field, surround)
              else mix((255, 255, 255), t.field, .85))
        d.rectangle((x, y, x + w - 1, y + h - 1), fill=fc)
        bevel_rect(d, t, box, raised=False, surround=surround, face=fc)
    elif style == "outline":
        oc = (t.accent if state == "focus"
              else t.accent2 if state == "error" else t.border)
        if not visible(oc, surround):
            oc = t.text  # always contrasts every surface by construction
        ow = t.bw + (1 if state == "focus" else 0)
        fill = t.field if random.random() < .8 else None
        rrect(d, t, box, fill=fill, outline=oc, width=ow,
              radius=min(t.radius_field, t.px(8)))
    elif style == "filled":
        rrect(d, t, box, fill=t.field, radius=min(t.radius_field, t.px(8)))
        fill_vis = visible(t.field, surround)
        underline = random.random() < .6
        if underline:
            uw = max(1, t.bw) * (2 if state == "focus" else 1)
            uc = (t.accent if state == "focus"
                  else t.accent2 if state == "error" else t.border)
            d.rectangle((x, y + h - uw, x + w - 1, y + h - 1), fill=uc)
        if not fill_vis:
            if underline:
                border, sides = False, (False, False, True, False)
            else:
                registered = False  # invisible fill: paint exists, no GT
    else:  # underline (Material): only the bottom edge is drawn
        uw = max(1, t.bw) * (2 if state == "focus" else 1)
        uc = (t.accent if state == "focus"
              else t.accent2 if state == "error" else t.border)
        if not visible(uc, surround):
            uc = t.muted
        d.rectangle((x, y + h - uw, x + w - 1, y + h - 1), fill=uc)
        border, sides = False, (False, False, True, False)

    cls = "dropdown" if dropdown else "input"
    iid = (gt.add(cls, box, par, border, sides, meta={"state": state})
           if registered else par)

    tx = x + t.px(10)
    if not dropdown and registered and random.random() < .12:
        s = t.px(14)
        w_icon(d, t, gt, iid, tx, y + (h - s) // 2, s, kind="search")
        tx += s + t.px(6)
    if state != "empty":
        col = (t.muted if state == "placeholder"
               else mix(t.muted, t.surface, .4) if state == "disabled"
               else t.text)
        ty = y + (h - t.fs) / 2 - 2
        if txt is None:
            txt = (phrase(t, "placeholder", random.randint(1, 3), cap=False)
                   if state == "placeholder"
                   else words(t, random.randint(1, 3), cap=False))
        b = draw_text(d, t, tx, ty, txt, "body", col,
                      maxw=x + w - t.px(30) - tx)
        gt.ink(b)
        if registered and b:
            gt.el[iid]["meta"]["text"] = d.last_text
    if dropdown:
        cx, cy = x + w - t.px(16), y + h / 2 - 2
        a = t.px(5)
        polygon(d, t, [(cx - a, cy - 2), (cx + a, cy - 2), (cx, cy + a - 1)],
                t.muted)
        gt.ink((cx - a, cy - 3, cx + a, cy + a))

    if state == "error" and registered:
        b = w_label(d, t, gt, par, x, y + h + 2, w,
                    txt=phrase(t, "error_empty", random.randint(1, 3),
                               cap=False),
                    role="small", color=t.accent2)
        if b:  # layout bottom includes the message; GT box stays exact
            return (x, y, x + w, b[3])
    return box


def w_check(d, t, gt, par, x, y, maxw, radio=False):
    s = t.px(random.choice([14, 16, 18]))
    checked = random.random() < t.checked_p
    disabled = random.random() < .07
    box = (x, y, x + s, y + s)
    acc = mix(t.accent, t.surface, .5) if disabled else t.accent
    if radio:
        ellipse(d, t, box, fill=t.field,
                outline=acc if checked else t.border, width=t.bw)
        if checked:
            ellipse(d, t, (x + s * .28, y + s * .28, x + s * .72, y + s * .72),
                    fill=acc)
            gt.ink((x + s * .28, y + s * .28, x + s * .72, y + s * .72))
    else:
        rrect(d, t, box, fill=acc if checked else t.field,
              outline=acc if checked else t.border, width=t.bw,
              radius=max(2, t.px(3)))
        if checked:
            line(d, t, [(x + s * .22, y + s * .55), (x + s * .42, y + s * .74),
                        (x + s * .78, y + s * .28)], t.accent_text,
                 max(2, t.px(2)))
            gt.ink((x + s * .18, y + s * .22, x + s * .82, y + s * .80))
    gt.add("radio" if radio else "checkbox", box, par, True,
           meta={"state": ("disabled" if disabled
                           else "checked" if checked else "unchecked")})
    w_label(d, t, gt, par, x + s + t.px(8), y + (s - t.fs) / 2 - 1,
            maxw - s - t.px(8),
            color=mix(t.muted, t.surface, .3) if disabled else None,
            ctx="settings")
    return (x, y, x + maxw, y + s)


def w_toggle(d, t, gt, par, x, y, maxw, surround=None):
    surround = surround or t.surface
    w, h = t.px(36), t.px(20)
    on = random.random() < t.on_p
    disabled = random.random() < .07
    box = (x, y, x + w, y + h)
    fill = t.accent if on else t.surface2
    if disabled:
        fill = mix(fill, surround, .35)
    if not visible(fill, surround):  # e.g. surface2 track on a zebra row
        for alt in (t.field, t.surface, mix(t.muted, fill, .4)):
            if visible(alt, surround):
                fill = alt
                break
    rrect(d, t, box, fill=fill, radius=0 if t.era == "legacy" else h // 2)
    cx = x + w - h // 2 if on else x + h // 2
    k = t.px(7)
    ellipse(d, t, (cx - k, y + t.px(3), cx + k, y + h - t.px(3)),
            fill=hsl(0, 0, .97))
    gt.add("toggle", box, par, True,
           meta={"state": ("disabled" if disabled
                           else "on" if on else "off")})
    w_label(d, t, gt, par, x + w + t.px(10), y + (h - t.fs) / 2 - 1,
            maxw - w - t.px(10), ctx="settings")
    return (x, y, x + maxw, y + h)


def w_slider(d, t, gt, par, x, y, w):
    h = t.px(18)
    ty = y + h // 2
    r = t.px(2)
    box = (x, y, x + w, y + h)
    d.rounded_rectangle((x, ty - r, x + w - 1, ty + r), r, fill=t.surface2)
    p = t.sample_frac()
    k = t.px(7)
    fx = min(max(x + int(p * w), x + k), x + w - k)  # knob stays inside box
    if fx - k > x:
        d.rounded_rectangle((x, ty - r, fx, ty + r), r, fill=t.accent)
    ellipse(d, t, (fx - k, ty - k, fx + k, ty + k), fill=t.accent)
    gt.add("slider", box, par, False)
    gt.ink((x, ty - r, x + w, ty + r))
    gt.ink((fx - k, ty - k, fx + k, ty + k))
    return box


def w_progress(d, t, gt, par, x, y, w, surround=None):
    surround = surround or t.surface
    h = t.px(random.choice([8, 10]))
    box = (x, y, x + w, y + h)
    track = t.surface2
    if not visible(track, surround):
        for alt in (t.field, t.surface, mix(t.muted, track, .4)):
            if visible(alt, surround):
                track = alt
                break
    rrect(d, t, box, fill=track, radius=h // 2)
    if random.random() < .10:  # indeterminate
        a = random.uniform(0, .7)
        rrect(d, t, (x + int(a * w), y, x + int((a + .28) * w), y + h),
              fill=t.accent, radius=h // 2)
    else:
        p = t.sample_frac()
        if p > 0:
            rrect(d, t, (x, y, x + max(h, int(p * w)), y + h),
                  fill=t.accent, radius=h // 2)
    gt.add("progress", box, par, True)
    return box


def w_image(d, t, gt, par, x, y, w, h, surround=None):
    surround = surround or t.surface
    box = (x, y, x + w, y + h)
    kind = random.choices(["mountains", "blocks", "gradient", "hatch",
                           "diag", "noise", "poster"],
                          [.24, .16, .16, .10, .12, .10, .12])[0]
    pid = None
    if kind == "gradient":
        c0 = mix(t.accent, t.surface2, random.uniform(.3, .8))
        c1 = mix(t.accent2, t.surface2, random.uniform(.2, .6))
        if not (visible(c0, surround) or visible(c1, surround)):
            c0 = mix(t.accent, t.surface2, .85)
        vgrad(d, t, box, c0, c1, radius=t.radius)
        pid = gt.add("image", box, par, True)
    elif kind == "diag":
        stops = [mix(random.choice([t.accent, t.accent2, t.muted]),
                     t.surface2, random.uniform(.2, .8))
                 for _ in range(random.randint(3, 5))]
        if not any(visible(c, surround) for c in stops):
            stops[0] = mix(t.accent, t.surface2, .85)
        diag_grad(d, t, box, stops, radius=t.radius)
        pid = gt.add("image", box, par, True)
    else:
        base = t.surface2
        if not visible(base, surround):
            base = mix(t.muted, t.surface2, .3)
        rrect(d, t, box, fill=base, radius=t.radius)
        pid = gt.add("image", box, par, True)
        c = mix(t.muted, base, .55)
        if kind == "mountains":
            mh = h * .45
            polygon(d, t, [(x + w * .15, y + h * .85),
                           (x + w * .45, y + h * .85 - mh),
                           (x + w * .65, y + h * .85)], c)
            polygon(d, t, [(x + w * .5, y + h * .85),
                           (x + w * .72, y + h * .85 - mh * .7),
                           (x + w * .9, y + h * .85)], c)
            k = t.px(7)
            ellipse(d, t, (x + w * .72, y + h * .15,
                           x + w * .72 + 2 * k, y + h * .15 + 2 * k), fill=c)
        elif kind == "blocks":
            # photo stand-in: hard interior right angles the heads must ignore
            for _ in range(random.randint(4, 9)):
                bw_ = random.uniform(.15, .5) * w
                bh_ = random.uniform(.15, .5) * h
                bx = x + random.uniform(0, w - bw_)
                by = y + random.uniform(0, h - bh_)
                col = mix(random.choice([t.accent, t.accent2, t.muted, c]),
                          t.surface2, random.uniform(.3, .9))
                d.rectangle((bx, by, bx + bw_ - 1, by + bh_ - 1), fill=col)
        elif kind == "noise":
            # photo-grain stand-in: numpy texture seeded through the global
            # random stream, pasted at native resolution (constructed art)
            import numpy as np
            rng = np.random.default_rng(random.getrandbits(32))
            c2 = mix(random.choice([t.muted, t.accent, t.accent2]), base,
                     random.uniform(.35, .70))
            if random.random() < .5:  # coarse grain: 2x block replication
                sm = rng.random(((h + 1) // 2, (w + 1) // 2),
                                dtype=np.float32)
                a_ = np.repeat(np.repeat(sm, 2, 0), 2, 1)[:h, :w]
            else:
                a_ = rng.random((h, w), dtype=np.float32)
            arr = (np.asarray(base, np.float32)[None, None]
                   * (1 - a_[..., None])
                   + np.asarray(c2, np.float32)[None, None] * a_[..., None])
            g = Image.fromarray(arr.astype("uint8"), "RGB")
            r_ = max(0, min(t.radius, w // 2, h // 2))
            if r_ > 0:
                mk = Image.new("L", (w, h), 0)
                ImageDraw.Draw(mk).rounded_rectangle(
                    (0, 0, w - 1, h - 1), radius=r_, fill=255)
                d.img.paste(g, (x, y), mk)
            else:
                d.img.paste(g, (x, y))
        elif kind == "poster":
            # geometric poster: overlapping translucent shapes, inset so the
            # boundary ring stays pure base fill (visibility already checked)
            ins = t.px(2)
            iw, ih_ = w - 2 * ins, h - 2 * ins
            if iw > 4 and ih_ > 4:
                for _ in range(random.randint(3, 6)):
                    col = random.choice([t.accent, t.accent2,
                                         mix(t.accent, t.accent2, .5),
                                         t.muted])
                    sw_ = random.uniform(.25, .70) * iw
                    sh_ = random.uniform(.25, .70) * ih_
                    sx = x + ins + random.uniform(0, iw - sw_)
                    sy = y + ins + random.uniform(0, ih_ - sh_)
                    _poster_shape(d, t, (sx, sy, sx + sw_, sy + sh_), col,
                                  random.uniform(.30, .65),
                                  circle=random.random() < .6)
        else:  # hatch
            step = t.px(random.choice([6, 8, 10]))
            for off in range(-h, w, step):
                line(d, t, [(x + max(0, off), y + max(0, -off)),
                            (x + min(w, off + h), y + min(h, w - off))], c, 1)
    if random.random() < .15:  # video-thumb play overlay
        s = t.px(22)
        cx, cy = x + w / 2, y + h / 2
        ellipse(d, t, (cx - s, cy - s, cx + s, cy + s), fill=hsl(0, 0, .12))
        polygon(d, t, [(cx - s * .3, cy - s * .45), (cx + s * .5, cy),
                       (cx - s * .3, cy + s * .45)], hsl(0, 0, .95))
        gt.ink((cx - s, cy - s, cx + s, cy + s))
    if random.random() < .15 and h > t.fs + t.px(12):  # caption overlay
        w_label(d, t, gt, pid, x + t.px(8), y + h - t.fs - t.px(8),
                w - t.px(16), role="small", color=hsl(0, 0, .97))
    return box


def w_chart(d, t, gt, par, x, y, w, h, surround=None):
    """Chart panel. Gridlines are deliberately neither registered nor inked:
    long hairlines that are NOT element borders are the hardest edge-head
    negatives in real dashboards."""
    surround = surround or t.surface
    box = (x, y, x + w, y + h)
    framed = random.random()
    pid = par
    if framed < .35 and visible(t.border, surround):
        rrect(d, t, box, outline=t.border, width=max(1, t.panel_bw or t.bw),
              radius=t.radius)
        pid = gt.add("image", box, par, True)
    elif framed < .60 and visible(t.surface2, surround):
        rrect(d, t, box, fill=t.surface2, radius=t.radius)
        pid = gt.add("image", box, par, True)
    # else: unframed - marks float, nothing registered for the plot region

    mlef = t.px(26)
    mbot = t.fs_sm + t.px(6)
    px0, py0 = x + mlef, y + t.px(8)
    px1, py1 = x + w - t.px(8), y + h - mbot
    if px1 - px0 < t.px(60) or py1 - py0 < t.px(40):
        return box
    gcol = mix(t.border, t.surface, .5)
    n = random.randint(3, 6)
    for i in range(n):
        gy = py0 + i * (py1 - py0) / (n - 1)
        d.line([(px0, gy), (px1, gy)], fill=gcol)
    if random.random() < .5:  # axis lines, slightly stronger, still no GT
        d.line([(px0, py0), (px0, py1)], fill=t.border)
        d.line([(px0, py1), (px1, py1)], fill=t.border)

    kind = random.choices(["line", "bars", "donut"], [.45, .4, .15])[0]
    if kind == "line":
        k = random.randint(5, 9)
        pts = [(px0 + i * (px1 - px0) / (k - 1),
                py1 - random.uniform(.08, .92) * (py1 - py0))
               for i in range(k)]
        line(d, t, pts, t.accent, max(2, t.px(2)))
        for (ax, ay), (bx_, by_) in zip(pts, pts[1:]):
            gt.ink((min(ax, bx_), min(ay, by_) - 1, max(ax, bx_),
                    max(ay, by_) + 1))
        if random.random() < .35:
            pts2 = [(p[0], py1 - random.uniform(.08, .92) * (py1 - py0))
                    for p in pts]
            line(d, t, pts2, t.muted, max(1, t.px(1)))
    elif kind == "bars":
        k = random.randint(5, 12)
        bw_ = (px1 - px0) / k
        for i in range(k):
            bh_ = random.uniform(.12, .95) * (py1 - py0)
            bx = px0 + i * bw_ + bw_ * .18
            d.rectangle((bx, py1 - bh_, bx + bw_ * .64, py1), fill=t.accent)
            gt.ink((bx, py1 - bh_, bx + bw_ * .64, py1))
    else:  # donut
        cx, cy = (px0 + px1) / 2, (py0 + py1) / 2
        r = min(px1 - px0, py1 - py0) * .42
        wdt = max(3, int(r * .35))
        a = random.uniform(60, 300)
        d.arc((cx - r, cy - r, cx + r, cy + r), 0, a, fill=t.accent, width=wdt)
        d.arc((cx - r, cy - r, cx + r, cy + r), a, 360, fill=t.surface2,
              width=wdt)
        gt.ink((cx - r, cy - r, cx + r, cy + r))

    for i in range(random.randint(2, 4)):  # tick labels
        gy = py0 + i * (py1 - py0) / max(1, n - 1) - t.fs_sm / 2
        w_label(d, t, gt, pid, x + t.px(2), gy, mlef - t.px(4),
                txt=f"{random.randint(0, 99)}", role="small", color=t.muted)
    nx = random.randint(2, 4)
    for i in range(nx):
        gx = px0 + i * (px1 - px0 - t.px(24)) / max(1, nx - 1)
        w_label(d, t, gt, pid, gx, py1 + t.px(2), t.px(34),
                txt=random.choice(MONTHS), role="small", color=t.muted)
    if random.random() < .5:  # legend
        s = t.px(9)
        lx, ly = px0 + t.px(4), y + t.px(4)
        d.rectangle((lx, ly, lx + s, ly + s), fill=t.accent)
        gt.ink((lx, ly, lx + s, ly + s))
        w_label(d, t, gt, pid, lx + s + t.px(5), ly - t.px(2), t.px(90),
                txt=words(t, 1), role="small", color=t.muted)
    return box


# --------------------------------------------- components (multi-software) --
def w_badge(d, t, gt, par, x, y, maxw=10 ** 6, txt=None, surround=None):
    """Status chip / filter pill. A filled pill is a visible boundary, so it
    registers border=True (same convention as toggles/pill buttons)."""
    surround = surround or t.surface
    txt = txt or (num_token(t) if random.random() < .3 else words(t, 1))
    font = t.font_for(txt, "small")
    w = int(font.getlength(txt, direction=t.direction(txt))) + t.px(14)
    h = t.fs_sm + t.px(8)
    if w > maxw:
        return None
    box = (x, y, x + w, y + h)
    fill = random.choice([mix(t.accent, t.surface, .18),
                          mix(t.accent2, t.surface, .18), t.surface2])
    if not visible(fill, surround):
        fill = mix(t.accent, t.surface, .4)
    rrect(d, t, box, fill=fill, radius=0 if t.era == "legacy" else h)
    b = draw_text(d, t, x + t.px(7), y + (h - t.fs_sm) / 2 - 1, txt,
                  "small", t.text)
    if b:
        gt.ink(b)
    gt.add("label", box, par, True, meta={"text": txt})
    return box


def w_chip_row(d, t, gt, par, x, y, maxw, surround=None):
    cx = x
    for _ in range(random.randint(2, 5)):
        b = w_badge(d, t, gt, par, cx, y, maxw=x + maxw - cx,
                    surround=surround)
        if b is None:
            break
        cx = b[2] + t.px(6)
    return (x, y, min(cx, x + maxw), y + t.fs_sm + t.px(8))


def _star(d, t, x, y, s, col):
    cx, cy, R, r = x + s / 2, y + s / 2, s / 2, s / 4.2
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rad = R if k % 2 == 0 else r
        pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    polygon(d, t, pts, col)


def w_stars(d, t, gt, par, x, y, n=5):
    """Rating row: one icon element covering all stars (glyph ink)."""
    s = t.px(12)
    filled = random.randint(1, n)
    for i in range(n):
        col = t.accent if i < filled else mix(t.muted, t.surface, .5)
        _star(d, t, x + i * (s + t.px(3)), y, s, col)
    box = (x, y, x + n * (s + t.px(3)) - t.px(3), y + s)
    gt.add("icon", box, par, False)
    gt.ink(box)
    return box


def w_segmented(d, t, gt, par, x, y, maxw, surround=None):
    """Segmented control. Every segment boundary is genuinely drawn (outer
    outline + separator lines), so segments register border=True; the active
    one additionally carries a fill."""
    surround = surround or t.surface
    if not visible(t.border, surround):
        return None
    n = random.randint(2, 4)
    h = t.fs + t.px(14)
    labels_ = [phrase(t, "nav", 1) for _ in range(n)]
    widths = [int(t.font_for(s, "button").getlength(
        s, direction=t.direction(s))) + 2 * t.px(12) for s in labels_]
    if sum(widths) > maxw:
        return None
    box = (x, y, x + sum(widths), y + h)
    r = min(t.radius_btn, t.px(8))
    rrect(d, t, box, outline=t.border, width=t.bw, radius=r)
    pid_ = gt.add("panel", box, par, True)
    active = random.randrange(n)
    cx = x
    for i, (s0, w0) in enumerate(zip(labels_, widths)):
        seg = (cx, y, cx + w0, y + h)
        if i == active:
            af = mix(t.accent, t.surface, .25)
            if not visible(af, surround):
                af = mix(t.accent, t.surface, .45)
            rrect(d, t, (cx + t.bw, y + t.bw, cx + w0 - t.bw, y + h - t.bw),
                  fill=af, radius=max(0, r - t.bw))
        gt.add("button", seg, pid_, True, meta={"text": s0})
        if i > 0:  # separator: internal hairline, deliberately no GT of its own
            d.line([(cx, y + 1), (cx, y + h - 2)], fill=t.border)
        b = draw_text(d, t, cx + t.px(12), y + (h - t.fs) / 2 - 1, s0,
                      "button", t.text if i == active else t.muted)
        if b:
            gt.ink(b)
        cx += w0
    return box


def w_breadcrumbs(d, t, gt, par, x, y, maxw):
    cx = x
    n = random.randint(2, 4)
    for i in range(n):
        last = i == n - 1
        b = w_label(d, t, gt, par, cx, y, x + maxw - cx,
                    txt=phrase(t, "nav", 1),
                    role="small", color=t.text if last else t.muted)
        if b is None:
            break
        cx = b[2] + t.px(6)
        if not last:
            if cx + t.px(20) >= x + maxw:
                break
            s = t.px(10)
            w_icon(d, t, gt, par, cx, y + 1, s, kind="chevron_r",
                   color=t.muted)
            cx += s + t.px(6)
    return (x, y, min(cx, x + maxw), y + t.fs_sm + t.px(4))


def w_kpi(d, t, gt, par, x, y, maxw):
    """Big-number stat (dashboards): display-size value + muted caption."""
    b = draw_text(d, t, x, y, num_token(t), "display", t.text, maxw)
    if b is None:
        return None
    gt.add("label", b, par, False, meta={"text": d.last_text})
    gt.ink(b)
    b2 = w_label(d, t, gt, par, x, b[3] + t.px(4), maxw,
                 txt=phrase(t, "kpi", random.randint(1, 3), cap=False),
                 role="small", color=t.muted)
    return (x, y, max(b[2], b2[2] if b2 else 0), (b2 or b)[3])


def w_pagination(d, t, gt, par, x, y, maxw, surround=None):
    """1 2 3 … page buttons: a row of aligned tiny siblings (frankenbox and
    verifier fuel)."""
    surround = surround or t.surface
    n = random.randint(3, 7)
    s = t.fs + t.px(12)
    active = random.randrange(n)
    outlined = random.random() < .5 and visible(t.border, surround)
    cx = x
    for i in range(n):
        if cx + s > x + maxw:
            break
        box = (cx, y, cx + s, y + s)
        col = t.muted
        meta = {"text": str(i + 1)}
        if i == active:
            rrect(d, t, box, fill=t.accent, radius=min(t.radius_btn, t.px(6)))
            gt.add("button", box, par, True, meta=meta)
            col = t.accent_text
        elif outlined:
            rrect(d, t, box, outline=t.border, width=t.bw,
                  radius=min(t.radius_btn, t.px(6)))
            gt.add("button", box, par, True, meta=meta)
        else:
            gt.add("button", box, par, False, meta=meta)  # ghost page number
        txt = str(i + 1)
        f = t.font_for(txt, "small")
        tb = d.textbbox((0, 0), txt, font=f)
        tx = cx + (s - (tb[2] - tb[0])) / 2 - tb[0]
        ty = y + (s - (tb[3] - tb[1])) / 2 - tb[1]
        d.text((tx, ty), txt, font=f, fill=col)
        gt.ink(d.textbbox((tx, ty), txt, font=f))
        cx += s + t.px(4)
    return (x, y, cx - t.px(4), y + s)


def w_msg_bubble(d, t, gt, par, x0, x1, y, outgoing, surround):
    """Chat message bubble: rounded panel + 1-3 text lines, optional time."""
    pad = t.px(10)
    maxw = int((x1 - x0) * random.uniform(.45, .62))
    lines = []
    for _ in range(random.randint(1, 3)):
        s0 = phrase(t, "chat", random.randint(2, 7), cap=False)
        f = t.font_for(s0, "body")
        s0 = fit_text(f, s0, maxw - 2 * pad, t.direction(s0))
        if s0:
            lines.append((s0, f))
    if not lines:
        return y
    bw_ = min(maxw, max(int(f.getlength(s0)) for s0, f in lines) + 2 * pad)
    bh = len(lines) * (t.fs + t.px(5)) - t.px(5) + 2 * pad
    bx = (x1 - bw_) if outgoing else x0
    box = (bx, y, bx + bw_, y + bh)
    if outgoing:
        fill, col = t.accent, t.accent_text
    else:
        fill, col = t.surface2, t.text
        if not visible(fill, surround):
            fill = t.surface if visible(t.surface, surround) \
                else mix(t.muted, t.surface2, .3)
    rrect(d, t, box, fill=fill, radius=t.px(10))
    bid = gt.add("panel", box, par, True)
    ty = y + pad
    for s0, f in lines:
        b = draw_text(d, t, bx + pad, ty, s0, "body", col)
        if b:
            gt.add("label", b, bid, False, meta={"text": s0})
            gt.ink(b)
        ty += t.fs + t.px(5)
    if random.random() < .5:  # timestamp under the bubble
        tx = bx + bw_ - t.px(40) if outgoing else bx
        w_label(d, t, gt, par, tx, y + bh + t.px(3), t.px(60),
                txt=f"{random.randint(0, 23):02d}:{random.randint(0, 59):02d}",
                role="small", color=t.muted)
        bh += t.fs_sm + t.px(4)
    return y + bh + t.gap


def _chrome_fill(t):
    """Bar fill + hairline pair used by every chrome strip (window_chrome
    convention): the hairline is guarded against the bar fill, so the bar
    boundary stays genuinely drawn no matter what is painted beside it."""
    fill = t.surface2 if visible(t.surface2, t.bg) else t.surface
    div = t.border if visible(t.border, fill) else t.muted
    return fill, div


def w_menubar(d, t, gt, W, y0=0):
    """Application menu bar (File/Edit/View...). The strip follows the
    chrome 'fill + guarded bottom hairline' pattern and registers 'navbar'
    border=True; items are border=False hit targets (text ink). One item is
    occasionally open/highlighted - its accent fill is a drawn boundary, so
    that item alone registers border=True."""
    h = t.px(random.randint(24, 30))
    fill, div = _chrome_fill(t)
    d.rectangle((0, y0, W - 1, y0 + h - 1), fill=fill)
    d.line([(0, y0 + h - 1), (W - 1, y0 + h - 1)], fill=div)
    bid = gt.add("navbar", (0, y0, W, y0 + h), None, True)
    n = random.randint(4, 8)
    hi = random.randrange(n) if random.random() < .25 else -1
    x = t.px(8)
    pv = max(2, t.px(2))
    for i in range(n):
        s0 = phrase(t, "menu", 1)
        f = t.font_for(s0, "small")
        tw = int(f.getlength(s0, direction=t.direction(s0)))
        if x + tw + t.px(16) > W - t.px(8):
            break
        item = (x, y0 + pv, x + tw + t.px(16), y0 + h - pv)
        col = t.text
        if i == hi:
            af = next((c for c in (t.accent, mix(t.accent, t.text, .5),
                                   t.text) if visible(c, fill)), t.text)
            d.rectangle((item[0], item[1], item[2] - 1, item[3] - 1), fill=af)
            gt.add("button", item, bid, True, meta={"text": s0})
            col = t.accent_text if af == t.accent else fill
        else:
            gt.add("button", item, bid, False, meta={"text": s0})
        b = draw_text(d, t, x + t.px(8), y0 + (h - t.fs_sm) / 2 - 1, s0,
                      "small", col)
        if b:
            gt.ink(b)
        x = item[2] + t.px(2)
    return y0 + h


def w_toolbar(d, t, gt, W, y0=0):
    """Dense icon-button toolbar strip below a menubar / title bar. Button
    groups are separated by vertical hairlines that get NO ground truth
    (a separator is not a box side). Modern themes use ghost icon buttons
    (border=False, glyph ink); legacy themes use raised-bevel squares
    (border=True). Occasional split buttons add a dropdown-arrow half."""
    s = t.px(random.randint(22, 28))
    h = s + 2 * t.px(5)
    fill, div = _chrome_fill(t)
    d.rectangle((0, y0, W - 1, y0 + h - 1), fill=fill)
    d.line([(0, y0 + h - 1), (W - 1, y0 + h - 1)], fill=div)
    bid = gt.add("navbar", (0, y0, W, y0 + h), None, True)
    by = y0 + (h - s) // 2
    x = t.px(8)
    legacy = t.era == "legacy"
    for g in range(random.randint(2, 4)):
        if g > 0:  # group separator: free-standing hairline, NO GT
            x += t.px(6)
            d.line([(x, y0 + t.px(5)), (x, y0 + h - t.px(6))],
                   fill=mix(div, fill, .5))
            x += t.px(7)
        stop = False
        for _ in range(random.randint(2, 5)):
            split_btn = random.random() < .12
            aw = t.px(13) if split_btn else 0
            if x + s + aw > W - t.px(40):
                stop = True
                break
            box = (x, by, x + s, by + s)
            if legacy:
                bevel_rect(d, t, box, raised=True, surround=fill, face=fill)
                gt.add("button", box, bid, True)
                icol = t.text
            else:
                gt.add("button", box, bid, False)
                icol = t.accent if random.random() < .2 else t.muted
            gs = max(8, s - t.px(10))
            gx, gy = x + (s - gs) // 2, by + (s - gs) // 2
            _icon_glyph(d, t, gx, gy, gs, icol)
            gt.ink((gx, gy, gx + gs, gy + gs))
            if split_btn:  # dropdown-arrow half of a split button
                abox = (x + s, by, x + s + aw, by + s)
                if legacy:
                    bevel_rect(d, t, abox, raised=True, surround=fill,
                               face=fill)
                    gt.add("button", abox, bid, True)
                else:
                    gt.add("button", abox, bid, False)
                cs = max(6, t.px(8))
                cx_ = x + s + (aw - cs) // 2
                cy_ = by + (s - cs) // 2
                _icon_glyph(d, t, cx_, cy_, cs, icol, kind="chevron_d")
                gt.ink((cx_, cy_, cx_ + cs, cy_ + cs))
            x += s + aw + t.px(3)
        if stop:
            break
    return y0 + h


def w_statusbar(d, t, gt, W, H):
    """Bottom status strip (Ln/Col, encoding, sync state): 'navbar'
    border=True with a guarded top hairline; 2-5 tiny segments whose
    separators are unregistered vertical hairlines. Returns its height."""
    h = t.px(random.randint(22, 28))
    yb = H - h
    fill, div = _chrome_fill(t)
    d.rectangle((0, yb, W - 1, H - 1), fill=fill)
    d.line([(0, yb), (W - 1, yb)], fill=div)
    bid = gt.add("navbar", (0, yb, W, H), None, True)
    x = t.px(10)
    n = random.randint(2, 5)
    for i in range(n):
        if random.random() < .25:
            sg = t.px(11)
            if x + sg > W - t.px(24):
                break
            w_icon(d, t, gt, bid, x, yb + (h - sg) // 2, sg, color=t.muted)
            x += sg + t.px(6)
        r = random.random()
        if r < .3:
            txt = f"Ln {random.randint(1, 400)}, Col {random.randint(1, 120)}"
        elif r < .5:
            txt = num_token(t)
        else:
            txt = phrase(t, "status", random.randint(1, 2), cap=False)
        b = w_label(d, t, gt, bid, x, yb + (h - t.fs_sm) / 2 - 1,
                    min(t.px(160), W - t.px(16) - x), txt=txt, role="small",
                    color=t.muted)
        if b is None:
            break
        x = b[2] + t.px(12)
        if i < n - 1:
            if x + t.px(60) > W - t.px(24):
                break
            d.line([(x, yb + t.px(4)), (x, H - t.px(5))],
                   fill=mix(div, fill, .5))  # segment separator: NO GT
            x += t.px(12)
    return h


def w_cookie_banner(d, t, gt, W, H, y0=0, top=False):
    """Consent strip across the bottom (or top) of the page, drawn into
    RESERVED space over bg only - the composer keeps this band empty, so it
    never overlaps registered content. Registers 'panel' border=True via
    guarded fill + a hairline on the content-facing side. Returns the new
    content bound (strip bottom if top=True, else strip top)."""
    h = t.fs + t.px(40)
    sy = y0 if top else H - h
    fill = next((c for c in (t.surface2, t.surface, t.field)
                 if visible(c, t.bg)), t.surface)
    div = t.border if visible(t.border, fill) else t.muted
    d.rectangle((0, sy, W - 1, sy + h - 1), fill=fill)
    if t.era == "legacy":
        bevel_rect(d, t, (0, sy, W, sy + h), raised=True, surround=t.bg,
                   face=fill)
    elif top:
        d.line([(0, sy + h - 1), (W - 1, sy + h - 1)], fill=div)
    else:
        d.line([(0, sy), (W - 1, sy)], fill=div)
    pid = gt.add("panel", (0, sy, W, sy + h), None, True)
    bh_y = sy + (h - t.fs - t.px(20)) // 2
    acc = random.choice(("Accept", "Accept all", "Agree", "Allow all",
                         "Got it"))
    aw = int(t.font_for(acc, "button").getlength(acc)) + 2 * t.px(18)
    dx = W - t.px(14) - aw
    if dx > W * .5:
        bb = w_button(d, t, gt, pid, dx, bh_y, style="primary", txt=acc,
                      maxw=aw, surround=fill)
        dx = bb[0]
        if random.random() < .75:
            dec = random.choice(("Decline", "Reject", "Manage settings",
                                 "Customize", "Only essential"))
            dw = int(t.font_for(dec, "button").getlength(dec)) + 2 * t.px(18)
            if dx - t.px(10) - dw > W * .45:
                bb2 = w_button(d, t, gt, pid, dx - t.px(10) - dw, bh_y,
                               style=random.choice(("ghost", "secondary")),
                               txt=dec, maxw=dw, surround=fill)
                dx = bb2[0]
    w_label(d, t, gt, pid, t.px(16), sy + (h - t.fs) / 2 - 1,
            dx - t.px(30), txt=phrase(t, "consent", random.randint(5, 9)),
            role="small")
    return (sy + h) if top else sy


def w_stepper(d, t, gt, par, x, y, w, surround=None):
    """Wizard progress header: numbered circles (icon elements with disc
    ink - circle corners are bare surround, same convention as avatars)
    joined by connector hairlines that get NO ground truth; optional step
    labels; the active step is accent-filled. Returns the bottom y."""
    surround = surround or t.surface
    n = random.randint(3, 5)
    cd = t.px(random.choice([22, 26]))
    pitch = w // n
    if pitch < cd + t.px(10):
        return y
    active = random.randrange(n)
    cy = y + cd // 2
    labels_on = pitch >= t.px(64) and random.random() < .8
    oc = next((c for c in (t.border, t.muted, t.text)
               if visible(c, surround)), t.text)
    for i in range(n):
        cx = x + i * pitch + (pitch - cd) // 2
        if i < n - 1:  # connector: free-standing hairline, NO GT
            nx = x + (i + 1) * pitch + (pitch - cd) // 2
            d.line([(cx + cd + t.px(4), cy), (nx - t.px(4), cy)],
                   fill=t.accent if i < active else oc)
        box = (cx, y, cx + cd, y + cd)
        if i <= active:
            ellipse(d, t, box, fill=t.accent)
            ncol = t.accent_text
        else:
            ellipse(d, t, box, outline=oc, width=t.bw)
            ncol = t.muted
        gt.add("icon", box, par, False)
        gt.ink(box)
        num = str(i + 1)
        f = t.font_for(num, "small")
        tb = d.textbbox((0, 0), num, font=f)
        d.text((cx + (cd - (tb[2] - tb[0])) / 2 - tb[0],
                y + (cd - (tb[3] - tb[1])) / 2 - tb[1]), num, font=f,
               fill=ncol)
        if labels_on:
            w_label(d, t, gt, par, x + i * pitch + t.px(4), y + cd + t.px(6),
                    pitch - t.px(8), txt=phrase(t, "nav", 1), role="small",
                    color=t.text if i == active else t.muted)
    return y + cd + (t.fs_sm + t.px(12) if labels_on else t.px(4))


def w_propgrid(d, t, gt, rect, parent=None, surround=None):
    """Enterprise property grid: dense two-column label:value rows (IDE /
    CAD / admin-tool style). Row separators are per-side GT (bottom only)
    when drawn; the label/value column divider is an unregistered vline
    (hard negative). Value cells alternate plain text, dropdown-style
    values (borderless hit targets) and bare checkboxes."""
    surround = surround or t.bg
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    if x1 - x0 < t.px(200) or y1 - y0 < t.px(100):
        card(d, t, gt, rect, parent, surround=surround)
        return
    sur = surround
    pid = parent
    if t.era == "legacy":
        d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=t.surface)
        bevel_rect(d, t, rect, raised=True, surround=surround)
        pid = gt.add("panel", rect, parent, True)
        sur = t.surface
    else:
        outlined = random.random() < .6 and visible(t.border, surround)
        if outlined or visible(t.surface, surround):
            rrect(d, t, rect, fill=t.surface,
                  outline=t.border if outlined else None,
                  width=max(1, t.panel_bw or t.bw),
                  radius=min(t.radius, t.px(6)))
            pid = gt.add("panel", rect, parent, True)
            sur = t.surface
    y = y0
    if random.random() < .4:  # grid header strip
        hh = t.fs + t.px(10)
        # the strip's outer edges (and the outer panel's top edge, which the
        # strip overwrites) sit against `surround`, not `sur` (= surface): guard
        # against BOTH so surface2==surround can't erase the panel top boundary.
        if visible(t.surface2, sur) and visible(t.surface2, surround):
            d.rectangle((x0, y, x1 - 1, y + hh - 1), fill=t.surface2)
            gt.add("panel", (x0, y, x1, y + hh), pid, True)
        w_label(d, t, gt, pid, x0 + t.px(8), y + (hh - t.fs_sm) // 2,
                x1 - x0 - t.px(12), txt=phrase(t, "heading", 1),
                role="small", color=t.muted)
        y += hh
    rh = t.fs + t.px(random.choice([8, 10, 12]))
    colx = x0 + int((x1 - x0) * random.uniform(.38, .52))
    seps = random.random() < .6 and visible(t.border, sur)
    top_y = y
    while y + rh <= y1 - t.px(2):
        row = (x0, y, x1, y + rh)
        rid = pid
        if seps:  # the drawn hairline IS the row's bottom side
            d.line([(x0, y + rh - 1), (x1 - 1, y + rh - 1)], fill=t.border)
            rid = gt.add("panel", row, pid, False, (False, False, True, False))
        w_label(d, t, gt, rid, x0 + t.px(8), y + (rh - t.fs_sm) // 2,
                colx - x0 - t.px(12), txt=phrase(t, "settings",
                                                 random.randint(1, 2)),
                role="small", color=t.muted)
        vx = colx + t.px(8)
        vw = x1 - t.px(8) - vx
        r = random.random()
        if r < .18 and rh >= t.px(16):  # bare checkbox value
            s = max(t.px(10), min(rh - t.px(4), t.px(14)))
            cy_ = y + (rh - s) // 2
            cbox = (vx, cy_, vx + s, cy_ + s)
            checked = random.random() < t.checked_p
            if t.era == "legacy":
                fc = t.field if visible(t.field, sur) else (255, 255, 255)
                d.rectangle((cbox[0], cbox[1], cbox[2] - 1, cbox[3] - 1),
                            fill=fc)
                bevel_rect(d, t, cbox, raised=False, surround=sur, face=fc)
                tick = t.text
            else:
                oc = next((c for c in ((t.accent if checked else t.border),
                                       t.border, t.muted, t.text)
                           if visible(c, sur)), t.text)
                rrect(d, t, cbox, fill=t.accent if checked else t.field,
                      outline=oc, width=t.bw, radius=max(1, t.px(2)))
                tick = t.accent_text
            if checked:
                line(d, t, [(vx + s * .22, cy_ + s * .55),
                            (vx + s * .42, cy_ + s * .74),
                            (vx + s * .78, cy_ + s * .28)], tick,
                     max(1, t.px(2)))
                gt.ink((vx + s * .18, cy_ + s * .22,
                        vx + s * .82, cy_ + s * .80))
            gt.add("checkbox", cbox, rid, True,
                   meta={"state": "checked" if checked else "unchecked"})
        elif r < .38:  # dropdown-style value: borderless hit target
            vb = (vx, y + 1, x1 - t.px(6), y + rh - 1)
            vid = gt.add("dropdown", vb, rid, False)
            b = draw_text(d, t, vx + t.px(2), y + (rh - t.fs_sm) // 2 - 1,
                          words(t, 1), "small", t.text,
                          maxw=vw - t.px(22))
            if b:
                gt.ink(b)
                gt.el[vid]["meta"]["text"] = d.last_text
            a = t.px(4)
            ccx, ccy = x1 - t.px(14), y + rh / 2 - 1
            polygon(d, t, [(ccx - a, ccy - 2), (ccx + a, ccy - 2),
                           (ccx, ccy + a - 1)], t.muted)
            gt.ink((ccx - a, ccy - 3, ccx + a, ccy + a))
        else:  # plain text value
            w_label(d, t, gt, rid, vx, y + (rh - t.fs_sm) // 2, vw,
                    txt=(num_token(t) if random.random() < .5
                         else words(t, random.randint(1, 2), cap=False)),
                    role="small")
        y += rh
    if random.random() < .8:  # column divider: free-standing vline, NO GT
        d.line([(colx, top_y), (colx, y - 1)], fill=mix(t.border, sur, .6))


# --------------------------------------------------------------- composers --
def _panel_paint(d, t, gt, rect, parent, surround=None):
    """Paint a card surface and register it iff its boundary is visible
    against the ACTUAL surround it is painted on. Invisible ('flush') regions
    paint nothing and register nothing; children parent to the enclosing
    container. Returns (parent_id, surround color for children)."""
    surround = surround or t.bg
    if t.era == "legacy":  # raised-bevel panel: boundary always drawn
        x0, y0, x1, y1 = (int(round(v)) for v in rect)
        d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=t.surface)
        bevel_rect(d, t, rect, raised=True, surround=surround,
                   face=t.surface)
        return gt.add("panel", rect, parent, True), t.surface
    outlined = t.panel_bw > 0 and visible(t.border, surround)
    if not (outlined or visible(t.surface, surround)):
        return parent, surround
    rrect(d, t, rect, fill=t.surface,
          outline=t.border if outlined else None,
          width=max(t.panel_bw, 1), radius=t.radius)
    return gt.add("panel", rect, parent, True), t.surface


def _inner_well(d, t, gt, par, x, y, w, h, surround=None):
    """Nested sub-panel inside a card -> true parent chains of depth 2-3."""
    surround = surround or t.surface
    rect = (x, y, x + w, y + h)
    inner = surround
    if t.era == "legacy":  # sunken-bevel well
        if visible(t.field, surround):
            d.rectangle((x, y, x + w - 1, y + h - 1), fill=t.field)
            inner = t.field
        bevel_rect(d, t, rect, raised=False, surround=surround, face=inner)
    elif visible(t.field, surround):
        rrect(d, t, rect, fill=t.field, radius=t.radius)
        inner = t.field
    elif visible(t.surface2, surround):
        rrect(d, t, rect, fill=t.surface2, radius=t.radius)
        inner = t.surface2
    elif visible(t.border, surround):
        rrect(d, t, rect, outline=t.border,
              width=max(1, t.panel_bw or t.bw), radius=t.radius)
    else:
        return y + h + t.gap  # nothing visibly paintable: no well, no GT
    wid = gt.add("panel", rect, par, True)
    pad = max(t.px(8), t.pad // 2)
    yy = y + pad
    ww = w - 2 * pad
    for _ in range(random.randint(1, 3)):
        if yy > y + h - pad - t.px(20):
            break
        kk = random.choice(["label", "input", "check", "button", "progress"])
        if kk == "label":
            b = w_label(d, t, gt, wid, x + pad, yy, ww)
            yy = (b[3] + t.px(6)) if b else yy + t.px(10)
        elif kk == "input" and yy + t.fs + t.px(22) < y + h - pad:
            bb = w_input(d, t, gt, wid, x + pad, yy, ww, surround=inner)
            yy = bb[3] + t.px(6)
        elif kk == "check":
            bb = w_check(d, t, gt, wid, x + pad, yy, ww)
            yy = bb[3] + t.px(6)
        elif kk == "button" and yy + t.fs + t.px(20) < y + h - pad:
            bb = w_button(d, t, gt, wid, x + pad, yy, maxw=ww, surround=inner)
            yy = bb[3] + t.px(6)
        else:
            bb = w_progress(d, t, gt, wid, x + pad, yy, ww, surround=inner)
            yy = bb[3] + t.px(6)
    return y + h + t.gap


def card(d, t, gt, rect, parent=None, depth=0, surround=None):
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    pid, sur = _panel_paint(d, t, gt, rect, parent, surround)
    pad = t.pad
    x, y = x0 + pad, y0 + pad
    w = (x1 - pad) - x
    if w < t.px(60) or y1 - y0 < t.px(70):
        return
    if random.random() < .9:
        b = w_label(d, t, gt, pid, x, y, w,
                    txt=phrase(t, "heading", random.randint(1, 3)),
                    role="heading")
        if b:
            y = b[3] + t.gap + 2
    if random.random() < .08:  # title-only card
        return
    y_end = min(y1 - pad,
                y0 + pad + int(t.fill_frac * (y1 - y0 - 2 * pad)))
    kinds = [k for k in KINDS if k != "well" or depth == 0]
    weights = [t.kind_w[k] for k in kinds]
    while y < min(y_end, y1 - pad - t.px(24)):
        k = random.choices(kinds, weights)[0]
        room = y1 - pad - y
        if k == "form" and room > t.fs + t.px(36):
            b = w_label(d, t, gt, pid, x, y, w,
                        txt=phrase(t, "settings", random.randint(1, 2)),
                        role="small", color=t.muted)
            y = (b[3] + t.px(5)) if b else y
            if random.random() < .35 and w >= t.px(220):
                w2 = (w - t.gap) // 2 + t.jitter(3)  # sloppy two-column split
                bb = w_input(d, t, gt, pid, x, y, w2,
                             dropdown=random.random() < .25, surround=sur)
                bb2 = w_input(d, t, gt, pid, x + w2 + t.gap, y,
                              w - t.gap - w2, surround=sur)
                y = max(bb[3], bb2[3]) + t.gap
            else:
                iw = max(t.px(80), int(w * random.uniform(.45, 1.0)))
                bb = w_input(d, t, gt, pid, x, y, iw, surround=sur)
                y = bb[3] + t.gap
        elif k == "dropdown" and room > t.fs + t.px(20):
            iw = max(t.px(80), int(w * random.uniform(.45, 1.0)))
            bb = w_input(d, t, gt, pid, x, y, iw, dropdown=True, surround=sur)
            y = bb[3] + t.gap
        elif k == "check" and room > t.px(22):
            bb = w_check(d, t, gt, pid, x, y, w, radio=random.random() < .35)
            y = bb[3] + t.gap
        elif k == "toggle" and room > t.px(24):
            bb = w_toggle(d, t, gt, pid, x, y, w, surround=sur)
            y = bb[3] + t.gap
        elif k == "slider" and room > t.px(22):
            iw = max(t.px(80), int(w * random.uniform(.5, 1.0)))
            bb = w_slider(d, t, gt, pid, x, y, iw)
            y = bb[3] + t.gap
        elif k == "progress" and room > t.px(16):
            iw = max(t.px(80), int(w * random.uniform(.5, 1.0)))
            bb = w_progress(d, t, gt, pid, x, y, iw, surround=sur)
            y = bb[3] + t.gap
        elif k == "buttons" and room > t.px(36):
            bb = w_button(d, t, gt, pid, x, y, style="primary", maxw=w,
                          surround=sur)
            if random.random() < .7 and bb[2] + t.px(8) < x + w - t.px(60):
                w_button(d, t, gt, pid, bb[2] + t.px(8), y,
                         style=random.choice(["secondary", "ghost", "tonal"]),
                         maxw=x + w - bb[2] - t.px(8), surround=sur)
            y = bb[3] + t.gap
        elif k == "image" and room > t.px(70):
            ih = min(room - t.px(8), t.px(random.randint(60, 130)))
            bb = w_image(d, t, gt, pid, x, y, w, ih, surround=sur)
            y = bb[3] + t.gap
        elif k == "chart" and room > t.px(110) and w >= t.px(160):
            ch = min(room - t.px(8), t.px(random.randint(90, 170)))
            bb = w_chart(d, t, gt, pid, x, y, w, ch, surround=sur)
            y = bb[3] + t.gap
        elif k == "divider" and room > t.px(12):
            yy = y + t.gap // 2
            # free-standing rule: drawn, but NO element and NO ink - an honest
            # hard negative ("a lone hairline is not a box side")
            d.line([(x, yy), (x + w - 1, yy)], fill=t.border)
            y = yy + t.gap // 2 + 1
        elif k == "well" and room > t.px(100) and w >= t.px(140):
            y = _inner_well(d, t, gt, pid, x, y, w,
                            min(room - t.px(8), t.px(random.randint(100, 180))),
                            surround=sur)
        elif k == "kpi" and room > t.fs_d + t.fs_sm + t.px(12):
            bb = w_kpi(d, t, gt, pid, x, y, w)
            y = (bb[3] + t.gap) if bb else y + t.px(8)
        elif k == "chips" and room > t.px(26):
            bb = w_chip_row(d, t, gt, pid, x, y, w, surround=sur)
            y = bb[3] + t.gap
        elif k == "segmented" and room > t.px(34):
            bb = w_segmented(d, t, gt, pid, x, y, w, surround=sur)
            y = (bb[3] + t.gap) if bb else y + t.px(8)
        elif k == "text" and room > t.fs + t.px(6):
            # proper paragraph: same-domain body sentences, slot-filled and
            # greedily wrapped to the card width; every line is its own
            # label GT + ink with the >= px(6) blob-separation line gap
            for ln in paragraph_lines(t, t.font, w,
                                      n_sentences=random.randint(1, 3)):
                if y > y1 - pad - t.fs - t.px(4):
                    break
                b = w_label(d, t, gt, pid, x, y, w, txt=ln, color=t.muted)
                if b is None:
                    break
                y = b[3] + t.px(6)
            y += t.gap - t.px(6)
        else:
            y += t.px(8)


def list_card(d, t, gt, rect, parent=None, surround=None):
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    pid, sur = _panel_paint(d, t, gt, rect, parent, surround)
    pad = t.pad
    y = y0 + pad
    if random.random() < .5:
        b = w_label(d, t, gt, pid, x0 + pad, y, x1 - x0 - 2 * pad,
                    txt=phrase(t, "heading", random.randint(1, 3)),
                    role="heading")
        if b:
            y = b[3] + t.gap
    pitch = t.px(random.choice([40, 48, 56]))
    inset = t.px(8)
    trailing = random.choice(["time", "toggle", "button", "chevron", "badge",
                              "none"])
    if trailing == "button" and pitch < t.px(56):
        trailing = "chevron"  # button height can reach px(40); needs the room
    leading = random.choice(["icon", "avatar", "none"])
    # one coherent content theme per list (settings rows, file list, ...)
    row_ctx = random.choice(["settings", "nav", "file", "product"])
    sep = random.random() < .45 and visible(t.border, sur)
    n = (y1 - pad - y) // pitch
    if n < 1:
        return
    active = random.randrange(n) if random.random() < .3 else -1
    two_line = pitch >= t.px(48)
    af = mix(t.accent, t.surface, .15)
    if not visible(af, sur):
        af = mix(t.accent, t.surface, .35)
    for i in range(n):
        # sloppy row rhythm: ±px(1-2) < the px(6) row gap, so no overlap
        ry = y + i * pitch + t.jitter(2)
        rh = pitch - t.px(6)
        row = (x0 + inset, ry, x1 - inset, ry + rh)
        if i == active:
            rrect(d, t, row, fill=af, radius=min(t.radius, t.px(8)))
            rid = gt.add("button", row, pid, True)
        elif sep:
            # the drawn hairline IS the row's bottom side
            d.line([(row[0], row[3] - 1), (row[2] - 1, row[3] - 1)],
                   fill=t.border)
            rid = gt.add("button", row, pid, False,
                         (False, False, True, False))
        else:
            rid = gt.add("button", row, pid, False)
        lx = row[0] + t.px(8)
        if leading == "icon":
            s = t.px(16)
            w_icon(d, t, gt, rid, lx, ry + (rh - s) // 2, s,
                   color=t.accent if i == active else t.muted)
            lx += s + t.px(10)
        elif leading == "avatar":
            s = min(t.px(26), rh - t.px(4))
            w_avatar(d, t, gt, rid, lx, ry + (rh - s) // 2, s)
            lx += s + t.px(10)
        tw_ = row[2] - t.px(96) - lx
        ty_ = ry + t.px(6) if two_line else ry + (rh - t.fs) // 2
        w_label(d, t, gt, rid, lx, ty_, max(t.px(40), tw_),
                color=t.text if i == active else None, ctx=row_ctx)
        if two_line:
            # >= stride+2 line gap so the two lines stay separate blobs;
            # preview line reads like an inbox notification (corpus cat)
            w_label(d, t, gt, rid, lx, ty_ + t.fs + t.px(6),
                    max(t.px(40), tw_),
                    txt=phrase(t, "notification", random.randint(2, 4),
                               cap=False),
                    role="small", color=t.muted)
        rx = row[2] - t.px(8)
        cy_ = ry + rh // 2
        if trailing == "time":
            w_label(d, t, gt, rid, rx - t.px(60), cy_ - t.fs_sm // 2,
                    t.px(58), txt=num_token(t), role="small", color=t.muted)
        elif trailing == "toggle":
            w_toggle(d, t, gt, rid, rx - t.px(38), cy_ - t.px(10), t.px(38),
                     surround=af if i == active else sur)
        elif trailing == "button":
            w_button(d, t, gt, rid, rx - t.px(74),
                     cy_ - (t.fs + t.px(16)) // 2,
                     style=random.choice(["secondary", "ghost"]),
                     maxw=t.px(74), surround=af if i == active else sur)
        elif trailing == "badge":
            w_badge(d, t, gt, rid, rx - t.px(64), cy_ - t.px(10),
                    maxw=t.px(64), surround=af if i == active else sur)
        elif trailing == "chevron":
            s = t.px(14)
            w_icon(d, t, gt, rid, rx - s, cy_ - s // 2, s, kind="chevron_r")


def w_table(d, t, gt, rect, parent=None, surround=None, ctx=None):
    """Header + aligned rows. Column alignment manufactures exactly the
    aligned-sibling corner pairs the verifier must learn to prune; vertical
    column separators are drawn with no GT (hard negatives). ``ctx``
    forces the first-column phrase context (file manager: ``"file"``)."""
    surround = surround or t.bg
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    if x1 - x0 < t.px(260) or y1 - y0 < t.px(120):
        card(d, t, gt, rect, parent, surround=surround)
        return
    outlined = random.random() < .6 and visible(t.border, surround)
    sur = surround
    if t.era == "legacy":  # raised-bevel data grid
        d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=t.surface)
        bevel_rect(d, t, rect, raised=True, surround=surround,
                   face=t.surface)
        pid = gt.add("panel", rect, parent, True)
        sur = t.surface
    elif outlined or visible(t.surface, surround):
        rrect(d, t, rect, fill=t.surface,
              outline=t.border if outlined else None,
              width=max(1, t.panel_bw or t.bw),
              radius=min(t.radius, t.px(8)))
        pid = gt.add("panel", rect, parent, True)
        sur = t.surface
    else:
        pid = parent
    ncol = random.randint(3, 6)
    wts = [random.uniform(.6, 1.6) for _ in range(ncol)]
    wts[0] *= 1.6
    tot = sum(wts)
    cols = []
    cx = x0
    for wt in wts:
        cw = int((x1 - x0) * wt / tot)
        cols.append((cx, cw))
        cx += cw
    hh = t.fs + t.px(16)
    head = (x0, y0, x1, y0 + hh)
    if visible(t.surface2, sur):
        d.rectangle((x0, y0, x1 - 1, y0 + hh - 1), fill=t.surface2)
        gt.add("panel", head, pid, True)
    elif visible(t.border, sur):
        d.line([(x0, y0 + hh - 1), (x1 - 1, y0 + hh - 1)], fill=t.border)
        gt.add("panel", head, pid, False, (False, False, True, False))
    cell_ctx = ctx or random.choice(["product", "file", "cell", "cell"])
    num_p = .75 if ctx == "file" else .50  # file tables: size/date columns
    for ccx, cw in cols:
        w_label(d, t, gt, pid, ccx + t.px(8), y0 + (hh - t.fs_sm) // 2,
                cw - t.px(12), txt=phrase(t, "table_header", 1),
                role="small", color=t.muted)
    zebra = random.random() < .4 and visible(t.surface2, sur)
    seps = random.random() < .5 and visible(t.border, sur)
    vlines = random.random() < .25
    rh = t.fs + t.px(random.choice([12, 16, 20]))
    trail = random.random() < .3
    y = y0 + hh
    i = 0
    while y + rh <= y1 - t.px(2):
        row = (x0, y, x1, y + rh)
        rid = pid
        row_fill = sur
        if zebra and i % 2 == 1:
            d.rectangle((x0, y, x1 - 1, y + rh - 1), fill=t.surface2)
            rid = gt.add("panel", row, pid, True)
            row_fill = t.surface2
        elif seps:
            d.line([(x0, y + rh - 1), (x1 - 1, y + rh - 1)], fill=t.border)
            rid = gt.add("panel", row, pid, False, (False, False, True, False))
        # rows with no visual delimitation are not registered: cells are GT
        for j, (ccx, cw) in enumerate(cols):
            if trail and j == ncol - 1:
                if rh >= t.px(24) and random.random() < .5:
                    w_toggle(d, t, gt, rid, ccx + t.px(8),
                             y + (rh - t.px(20)) // 2, cw - t.px(10),
                             surround=row_fill)
                else:
                    s = t.px(14)
                    w_icon(d, t, gt, rid, ccx + t.px(8), y + (rh - s) // 2, s,
                           kind="dots")
            else:
                if j == 0:
                    txt = phrase(t, cell_ctx, random.randint(1, 2))
                else:
                    # number-heavy columns; text cells draw cell_values, so
                    # {name} assignee cells resolve to the World's people
                    txt = (num_token(t) if random.random() < num_p
                           else phrase(t, "cell", random.randint(1, 2)))
                w_label(d, t, gt, rid, ccx + t.px(8), y + (rh - t.fs) // 2,
                        cw - t.px(12), txt=txt,
                        color=t.text if j == 0 else t.muted)
        y += rh
        i += 1
    if vlines:
        for ccx, _ in cols[1:]:
            d.line([(ccx, y0 + hh), (ccx, y - 1)],
                   fill=mix(t.border, t.surface, .6))


def navbar(d, t, gt, W, y0=0):
    h = t.px(random.choice([48, 56, 60]))
    on_accent = random.random() < .35
    fill = t.accent if on_accent else t.surface
    if t.grad_navbar:
        vgrad(d, t, (0, y0, W, y0 + h), mix((255, 255, 255), fill, .12), fill)
    else:
        d.rectangle((0, y0, W - 1, y0 + h - 1), fill=fill)
    if not on_accent:
        d.line([(0, y0 + h - 1), (W - 1, y0 + h - 1)], fill=t.border)
    nid = gt.add("navbar", (0, y0, W, y0 + h), None, True)
    col = t.accent_text if on_accent else t.text
    mut = mix(t.accent_text, fill, .8) if on_accent else t.muted
    title_w = min(t.px(300), int(W * .38))
    # ~1/3 of navbars carry the app brand = the screen World's org, so the
    # same org name recurs wherever {org} slots resolve on this screen
    title = (t.world["org"] if random.random() < .35
             else phrase(t, "nav", random.randint(1, 2)))
    w_label(d, t, gt, nid, t.px(18), y0 + (h - t.fs - 4) / 2, title_w,
            txt=title, role="heading", color=col)
    right_lim = t.px(18) + title_w + t.px(12)  # never overpaint the title
    x = W - t.px(30)
    if random.random() < .3 and x - t.px(26) > right_lim:
        s = t.px(26)
        w_avatar(d, t, gt, nid, x - s, y0 + (h - s) // 2, s)
        x -= s + t.px(14)
    for _ in range(random.randint(1, 3)):
        s = t.px(18)
        if x - s < right_lim:
            break
        w_icon(d, t, gt, nid, x - s, y0 + (h - s) // 2, s, color=mut)
        x -= s + t.px(16)
    if random.random() < .4 and x - t.px(90) > right_lim:
        bw_ = t.px(90)
        bb = w_button(d, t, gt, nid, x - bw_, y0 + (h - t.fs - t.px(20)) / 2,
                      style="secondary" if on_accent else "primary",
                      maxw=bw_, surround=fill)
        x = bb[0] - t.px(14)
    if random.random() < .25 and x - t.px(340) > t.px(170):
        iw = min(t.px(random.randint(160, 260)), x - t.px(350))
        w_input(d, t, gt, nid, t.px(330), y0 + (h - t.fs - t.px(18)) / 2, iw,
                surround=fill, style="outline", state="placeholder")
    return y0 + h


def tabs(d, t, gt, W, y0):
    """Tab strip: ghost-text tabs; only the active one draws its bottom
    accent indicator (a per-side border)."""
    h = t.px(36)
    if visible(t.border, t.bg):
        d.line([(0, y0 + h - 1), (W - 1, y0 + h - 1)], fill=t.border)
        sid = gt.add("panel", (0, y0, W, y0 + h), None, False,
                     (False, False, True, False))
    else:
        sid = gt.add("panel", (0, y0, W, y0 + h), None, False)
    x = t.px(16)
    n = random.randint(3, 5)
    active = random.randrange(n)
    for i in range(n):
        s0 = phrase(t, "nav", 1)
        font = t.font_for(s0, "button")
        tb_w = int(font.getlength(s0, direction=t.direction(s0))) + 2 * t.px(12)
        if x + tb_w > W - t.px(8):
            break
        tab = (x, y0, x + tb_w, y0 + h)
        b = draw_text(d, t, x + t.px(12), y0 + (h - t.fs) / 2 - 1, s0,
                      "button", t.accent if i == active else t.muted)
        if b:
            gt.ink(b)
        if i == active:
            uw = max(2, t.px(2))
            d.rectangle((x, y0 + h - uw, x + tb_w - 1, y0 + h - 1),
                        fill=t.accent)
            gt.add("button", tab, sid, False, (False, False, True, False),
                   meta={"text": s0})
        else:
            gt.add("button", tab, sid, False, meta={"text": s0})
        x += tb_w + t.px(6)
    return y0 + h


def sidebar(d, t, gt, y0, H, W, side="left"):
    collapsed = random.random() < .15
    w = t.px(56) if collapsed else t.px(random.choice([200, 224, 248]))
    if side == "left":
        rx0, rx1, lx = 0, w, w - 1
    else:
        rx0, rx1, lx = W - w, W, W - w
    d.rectangle((rx0, y0, rx1 - 1, H - 1), fill=t.surface)
    div = t.border
    if not (visible(t.surface, t.bg) or visible(div, t.bg)):
        div = t.muted  # boundary must actually be visible (border=True)
    d.line([(lx, y0), (lx, H - 1)], fill=div)
    sid = gt.add("panel", (rx0, y0, rx1, H), None, True)
    y = y0 + t.pad + t.px(6)
    n = random.randint(4, 7)
    active = random.randrange(n) if random.random() < .9 else -1
    for i in range(n):
        if y + t.px(34) > H:
            break
        row = (rx0 + t.px(8), y, rx1 - t.px(8), y + t.px(34))
        if i == active:
            rrect(d, t, row, fill=mix(t.accent, t.surface, .18),
                  radius=min(t.radius, t.px(8)))
            gt.add("button", row, sid, True)
        else:
            gt.add("button", row, sid, False)
        col = t.accent if i == active else t.muted
        s = t.px(16)
        ix = rx0 + (w - s) // 2 if collapsed else rx0 + t.px(18)
        w_icon(d, t, gt, sid, ix, y + t.px(8), s, color=col)
        if not collapsed:
            w_label(d, t, gt, sid, rx0 + t.px(44), y + t.px(9), w - t.px(56),
                    color=t.text if i == active else t.muted, ctx="nav")
        y += t.px(40)
    return w


def footer(d, t, gt, W, H):
    h = t.px(random.choice([36, 44, 56]))
    y0 = H - h
    d.rectangle((0, y0, W - 1, H - 1), fill=t.surface)
    div = t.border
    if not (visible(t.surface, t.bg) or visible(div, t.bg)):
        div = t.muted
    d.line([(0, y0), (W - 1, y0)], fill=div)
    fid = gt.add("navbar", (0, y0, W, H), None, True)
    x = t.px(18)
    for _ in range(random.randint(2, 4)):
        b = w_label(d, t, gt, fid, x, y0 + (h - t.fs) / 2, t.px(140),
                    txt=phrase(t, "nav", random.randint(1, 2), cap=False),
                    role="small", color=t.muted)
        if not b:
            break
        x = b[2] + t.px(24)
        if x > W - t.px(160):
            break
    if random.random() < .5:
        s = t.px(16)
        for k in range(random.randint(1, 3)):
            w_icon(d, t, gt, fid, W - t.px(26) - k * t.px(28),
                   y0 + (h - s) // 2, s)
    return h


def window_chrome(d, t, gt, W, H):
    """OS title bar or browser chrome across the top. Drawn FIRST so the
    archetype paints below the returned content offset. Every bar carries a
    bottom hairline whose color is guarded against the bar fill, so the bar
    boundary stays genuinely drawn no matter what the archetype paints
    underneath (the outside strip then always contains fill+hairline rows,
    which no uniform content color can match simultaneously)."""
    browser = random.random() < .5
    t.window_chrome = "browser" if browser else "os_title"  # provenance only
    fill = t.surface2 if visible(t.surface2, t.bg) else t.surface
    div = t.border if visible(t.border, fill) else t.muted
    bar_h = t.px(random.randint(30, 36))
    d.rectangle((0, 0, W - 1, bar_h - 1), fill=fill)
    d.line([(0, bar_h - 1), (W - 1, bar_h - 1)], fill=div)
    bid = gt.add("navbar", (0, 0, W, bar_h), None, True)
    # traffic-light dots: one icon element (disc ink; circle corners are
    # bare fill, so border=False - same convention as avatars)
    r = t.px(5)
    gap = t.px(8)
    cy = bar_h // 2
    cx = t.px(14) + r
    for hue, sat, li in ((8, .72, .58), (45, .78, .55), (130, .50, .48)):
        ellipse(d, t, (cx - r, cy - r, cx + r, cy + r), fill=hsl(hue, sat, li))
        cx += 2 * r + gap
    ib = (t.px(14), cy - r, cx - gap, cy + r)
    gt.add("icon", ib, bid, False)
    gt.ink(ib)
    dots_end = ib[2] + t.px(10)
    if not browser:  # OS title bar: centered window title
        s0 = phrase(t, "heading", random.randint(1, 3))
        f = t.font_for(s0, "small")
        s0 = fit_text(f, s0, W * .5, t.direction(s0))
        if s0:
            tw = f.getlength(s0, direction=t.direction(s0))
            tx = (W - tw) / 2
            if tx > dots_end:
                b = draw_text(d, t, tx, (bar_h - t.fs_sm) / 2 - 1, s0,
                              "small", t.muted)
                if b and b[2] > b[0] and b[3] > b[1]:
                    gt.add("label", b, bid, False, meta={"text": s0})
                    gt.ink(b)
        return bar_h

    # browser: tabs share the title bar (Chromium-style), then a URL row
    tab_fill = next((c for c in (t.surface, t.field, t.bg)
                     if visible(c, fill)), None)
    active = random.randrange(3)
    x = dots_end
    for i in range(random.randint(2, 4)):
        s0 = phrase(t, "nav", 1)
        f = t.font_for(s0, "small")
        tw = int(f.getlength(s0, direction=t.direction(s0))) + 2 * t.px(14)
        if x + tw > W - t.px(60):
            break
        tab = (x, t.px(4), x + tw, bar_h)
        if i == active and tab_fill is not None:
            rrect(d, t, tab, fill=tab_fill,
                  radius=min(t.px(6), t.radius_btn))
            gt.add("button", tab, bid, True, meta={"text": s0})
        else:
            gt.add("button", tab, bid, False,  # ghost tab: ink only
                   meta={"text": s0})
        b = draw_text(d, t, x + t.px(14),
                      t.px(4) + (bar_h - t.px(4) - t.fs_sm) / 2 - 1, s0,
                      "small", t.text if i == active else t.muted)
        if b:
            gt.ink(b)
        x += tw + t.px(4)
    # the active tab rrect painted over the hairline: redraw it so the tab's
    # bottom side (and the bar's) is genuinely drawn (invariant 4)
    d.line([(0, bar_h - 1), (W - 1, bar_h - 1)], fill=div)
    # URL bar row
    url_h = t.px(random.randint(36, 40))
    url_fill = next((c for c in (t.surface, t.field, t.bg)
                     if visible(c, fill)), None)
    if url_fill is None:
        return bar_h
    div2 = t.border if visible(t.border, url_fill) else t.muted
    d.rectangle((0, bar_h, W - 1, bar_h + url_h - 1), fill=url_fill)
    d.line([(0, bar_h + url_h - 1), (W - 1, bar_h + url_h - 1)], fill=div2)
    uid = gt.add("navbar", (0, bar_h, W, bar_h + url_h), None, True)
    s = t.px(14)
    ix = t.px(12)
    for kind in ("chevron_l", "chevron_r"):
        w_icon(d, t, gt, uid, ix, bar_h + (url_h - s) // 2, s, kind=kind)
        ix += s + t.px(10)
    iw = min(W - ix - t.px(60), t.px(random.randint(380, 640)))
    if iw > t.px(120):
        w_input(d, t, gt, uid, ix + t.px(6),
                bar_h + (url_h - t.fs - t.px(18)) // 2, iw,
                surround=url_fill, style="outline", state="filled",
                txt=phrase(t, "url", 1, cap=False))
    return bar_h + url_h


def _leaf(d, t, gt, rect, parent, surround=None):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    opts, wts = ["card"], [.74]
    if h >= t.px(200):
        opts.append("list")
        wts.append(.14)
    if w >= t.px(420) and h >= t.px(220):
        opts.append("table")
        wts.append(.12)
    if w >= t.px(240) and h >= t.px(150):
        opts.append("props")
        wts.append(.18 if t.era == "legacy" else .06)
    k = random.choices(opts, wts)[0]
    if k == "list":
        list_card(d, t, gt, rect, parent, surround=surround)
    elif k == "table":
        w_table(d, t, gt, rect, parent, surround=surround)
    elif k == "props":
        w_propgrid(d, t, gt, rect, parent, surround=surround)
    else:
        card(d, t, gt, rect, parent, surround=surround)


def split(d, t, gt, rect, depth, parent=None, surround=None):
    surround = surround or t.bg
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    if depth <= 0 or w < t.px(280) or h < t.px(180) or random.random() < .2:
        _leaf(d, t, gt, rect, parent, surround)
        return
    if random.random() < .25 and w > t.px(340) and h > t.px(240):
        # visible grouping container -> true parent chains of depth 2-3.
        # Visibility is judged against the ACTUAL surround (nested containers
        # sit on the outer container's fill, not on bg). If nothing can be
        # visibly painted, paint nothing and register nothing (invariant 4).
        fill_ok = visible(t.surface2, surround)
        line_ok = visible(t.border, surround)
        if fill_ok and (random.random() < .5 or not line_ok):
            rrect(d, t, rect, fill=t.surface2, radius=t.radius)
            parent = gt.add("panel", rect, parent, True)
            surround = t.surface2
        elif line_ok:
            rrect(d, t, rect, outline=t.border,
                  width=max(1, t.panel_bw or t.bw), radius=t.radius)
            parent = gt.add("panel", rect, parent, True)
        if fill_ok or line_ok:
            m = t.px(8)
            x0, y0, x1, y1 = x0 + m, y0 + m, x1 - m, y1 - m
            w, h = x1 - x0, y1 - y0
    axis = "v" if (w / h > 1.25 or (h / w <= 1.1 and random.random() < .5)) else "h"
    k = 2 if random.random() < .7 else 3
    parts = [random.uniform(.7, 1.3) for _ in range(k)]
    s = sum(parts)
    g = t.gap
    if axis == "v":
        widths = [(w - (k - 1) * g) * p / s for p in parts]
        x = x0
        for ww in widths:
            split(d, t, gt, (x, y0, x + ww, y1), depth - 1, parent, surround)
            x += ww + g
    else:
        heights = [(h - (k - 1) * g) * p / s for p in parts]
        yv = y0
        for hh in heights:
            split(d, t, gt, (x0, yv, x1, yv + hh), depth - 1, parent, surround)
            yv += hh + g


# -------------------------------------------------------------- archetypes --
def _hero_panel(d, t, gt, rect):
    """Stand-alone card on bg that must always be visible (login, dialog)."""
    if t.era == "legacy":
        x0, y0, x1, y1 = (int(round(v)) for v in rect)
        d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=t.surface)
        bevel_rect(d, t, rect, raised=True, surround=t.bg, face=t.surface)
        return gt.add("panel", rect, None, True)
    outline = None
    if t.panel_bw or not visible(t.surface, t.bg):
        outline = t.border if visible(t.border, t.bg) else t.muted
    rrect(d, t, rect, fill=t.surface, outline=outline,
          width=max(t.panel_bw, t.bw), radius=t.radius)
    return gt.add("panel", rect, None, True)


def login_card(d, t, gt, rect):
    x0, y0, x1, y1 = rect
    pid = _hero_panel(d, t, gt, rect)
    pad = max(t.pad, t.px(16))
    x, y = x0 + pad, y0 + pad
    w = x1 - pad - x
    if random.random() < .4:
        s = t.px(36)
        w_avatar(d, t, gt, pid, x0 + (x1 - x0 - s) // 2, y, s)
        y += s + t.gap
    b = w_label(d, t, gt, pid, x, y, w,
                txt=phrase(t, "heading", random.randint(1, 3)),
                role="heading")
    if b:
        y = b[3] + t.gap + t.px(4)
    for _ in range(random.randint(2, 4)):
        if y + 2 * t.fs + t.px(28) > y1 - pad - t.px(40):
            break
        b = w_label(d, t, gt, pid, x, y, w,
                    txt=phrase(t, "settings", random.randint(1, 2)),
                    role="small", color=t.muted)
        y = (b[3] + t.px(5)) if b else y
        bb = w_input(d, t, gt, pid, x, y, w, surround=t.surface)
        y = bb[3] + t.gap
    if random.random() < .5 and y + t.px(24) < y1 - pad - t.px(34):
        bb = w_check(d, t, gt, pid, x, y, w)
        y = bb[3] + t.gap
    if y + t.fs + t.px(18) < y1 - pad:
        bb = w_button(d, t, gt, pid, x, y, style="primary",
                      txt=words(t, 1), maxw=w)
        y = bb[3] + t.gap
    if random.random() < .5 and y + t.fs + t.px(16) < y1 - pad:
        w_button(d, t, gt, pid, x, y, style="ghost",
                 txt=words(t, random.randint(1, 2)), maxw=w)


def compose_dashboard(d, t, gt, W, H, y0=0):
    ytop = navbar(d, t, gt, W, y0) if random.random() < .85 else y0
    if random.random() < .2:
        ytop = tabs(d, t, gt, W, ytop)
    hbot = footer(d, t, gt, W, H) if random.random() < .15 else 0
    xl = xr = 0
    if W >= t.px(960) and random.random() < .5:
        side = "left" if random.random() < .8 else "right"
        sw = sidebar(d, t, gt, ytop, H - hbot, W, side)
        xl, xr = (sw, 0) if side == "left" else (0, sw)
    m = t.gap + 2
    split(d, t, gt, (xl + m, ytop + m, W - xr - m, H - hbot - m),
          depth=random.choice([1, 2, 2, 2, 3]))


def compose_centered(d, t, gt, W, H, y0=0):
    ytop = navbar(d, t, gt, W, y0) if random.random() < .3 else y0
    cw = min(W - 2 * t.pad, t.px(random.randint(340, 460)))
    ch = min(H - ytop - 2 * t.pad, t.px(random.randint(300, 480)))
    x0 = (W - cw) // 2
    cy0 = ytop + max(t.pad, int((H - ytop - ch) * random.uniform(.2, .5)))
    login_card(d, t, gt, (x0, cy0, x0 + cw, cy0 + ch))


def compose_settings(d, t, gt, W, H, y0=0):
    ytop = navbar(d, t, gt, W, y0) if random.random() < .7 else y0
    cw = min(W - 2 * (t.gap + 2), t.px(random.randint(520, 720)))
    x0 = (W - cw) // 2
    y = ytop + t.gap + 2
    while y < H - t.px(140):
        ch = min(H - y - t.gap, t.px(random.randint(160, 320)))
        rect = (x0, y, x0 + cw, y + ch)
        r = random.random()
        if r < .3:
            list_card(d, t, gt, rect)
        elif r < .42:
            w_propgrid(d, t, gt, rect)
        else:
            card(d, t, gt, rect)
        # sloppy stack rhythm: jittered gap stays >= 1px (no card overlap)
        y += ch + max(1, t.gap + t.jitter(3))


def compose_table_page(d, t, gt, W, H, y0=0):
    hbot = 0
    if random.random() < (.6 if t.era == "legacy" else .25):
        # native data app: menubar/toolbar/statusbar chrome instead of navbar
        ytop = w_menubar(d, t, gt, W, y0)
        if random.random() < .7:
            ytop = w_toolbar(d, t, gt, W, ytop)
        if random.random() < .5:
            hbot = w_statusbar(d, t, gt, W, H)
    else:
        ytop = navbar(d, t, gt, W, y0) if random.random() < .9 else y0
    H_ = H - hbot
    m = t.gap + 2
    ty = ytop + m
    if random.random() < .7:  # toolbar row on bg: search + actions
        iw = min(t.px(random.randint(180, 280)), W // 3)
        w_input(d, t, gt, None, m, ty, iw, surround=t.bg,
                style="outline", state="placeholder")
        bx = W - m - t.px(96)
        if bx > m + iw + t.gap:  # narrow screens: actions must not overlap
            w_button(d, t, gt, None, bx, ty, style="primary", maxw=t.px(96),
                     surround=t.bg)
            if random.random() < .5 and bx - t.px(94) > m + iw + t.gap:
                w_button(d, t, gt, None, bx - t.px(94), ty,
                         style="secondary", maxw=t.px(86), surround=t.bg)
        ty += t.fs + t.px(20) + m
    bottom = H_ - m
    if random.random() < .4 and bottom - ty > t.px(300):
        bottom = H_ - m - t.px(40)
    w_table(d, t, gt, (m, ty, W - m, bottom))
    if bottom < H_ - m:
        w_pagination(d, t, gt, None, m, bottom + t.px(8), W - 2 * m,
                     surround=t.bg)


def compose_sparse(d, t, gt, W, H, y0=0):
    if random.random() < .5:
        navbar(d, t, gt, W, y0)
    cw = min(W - 2 * t.pad, t.px(random.randint(300, 420)))
    ch = min(H - y0 - 2 * t.pad, t.px(random.randint(150, 240)))
    x0 = int((W - cw) * random.uniform(.3, .7))
    py0 = y0 + int((H - y0 - ch) * random.uniform(.25, .6))
    rect = (x0, py0, x0 + cw, py0 + ch)
    pid = _hero_panel(d, t, gt, rect)
    pad = t.pad
    x, y = x0 + pad, py0 + pad
    w = cw - 2 * pad
    yb = py0 + ch - pad
    if random.random() < .5:  # empty state
        s = t.px(28)
        w_icon(d, t, gt, pid, x0 + (cw - s) // 2, y, s)
        y += s + t.gap
        b = w_label(d, t, gt, pid, x, y, w, role="heading",
                    ctx="error_empty")
        y = (b[3] + t.gap) if b else y
        b = w_label(d, t, gt, pid, x, y, w,
                    txt=phrase(t, "error_empty", random.randint(3, 7),
                               cap=False),
                    color=t.muted)
        y = (b[3] + t.gap) if b else y
        if y + t.fs + t.px(18) < yb:
            w_button(d, t, gt, pid, x, y, style="primary", maxw=w)
    else:  # dialog
        b = w_label(d, t, gt, pid, x, y, w,
                    txt=phrase(t, "heading", random.randint(1, 3)),
                    role="heading")
        y = (b[3] + t.gap) if b else y
        by = yb - (t.fs + t.px(20))
        # dialog body: a wrapped same-domain paragraph (fit-guarded so the
        # button row below keeps its room)
        for ln in paragraph_lines(t, t.font, w,
                                  n_sentences=random.randint(1, 2)):
            if y + t.fs + t.px(6) > by - t.px(4):
                break
            b = w_label(d, t, gt, pid, x, y, w, txt=ln, color=t.muted)
            if b is None:
                break
            y = b[3] + t.px(6)
        if by > y:
            bb = w_button(d, t, gt, pid, x0 + cw - pad - t.px(88), by,
                          style="primary", maxw=t.px(88))
            if bb[0] - t.px(88) > x0 + pad:  # ghost only if it fits
                w_button(d, t, gt, pid, bb[0] - t.px(88), by, style="ghost",
                         maxw=t.px(80))


def _tile_grid(d, t, gt, rect, surround=None):
    """Uniform product/file/album tiles (e-commerce, file manager, media):
    image + title + price/meta, perfectly aligned siblings in both axes."""
    surround = surround or t.bg
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    cols = max(2, (x1 - x0) // t.px(230))
    g = t.gap
    tw = (x1 - x0 - (cols - 1) * g) // cols
    th = min(y1 - y0, t.px(random.randint(200, 280)))
    if tw < t.px(120) or th < t.px(140):
        card(d, t, gt, rect, surround=surround)
        return
    show_btn = random.random() < .5
    show_stars = random.random() < .5
    ih = int(th * random.uniform(.40, .55))  # same crop line on every tile
    y = y0
    while y + th <= y1:
        for c in range(cols):
            x = x0 + c * (tw + g)
            pid, sur = _panel_paint(d, t, gt, (x, y, x + tw, y + th), None,
                                    surround)
            pad = max(t.px(8), t.pad // 2)
            w_image(d, t, gt, pid, x + pad, y + pad, tw - 2 * pad, ih,
                    surround=sur)
            yy = y + pad + ih + t.px(6)
            b = w_label(d, t, gt, pid, x + pad, yy, tw - 2 * pad,
                        txt=phrase(t, "product", random.randint(1, 3)))
            yy = (b[3] + t.px(4)) if b else yy + t.px(14)
            b = w_label(d, t, gt, pid, x + pad, yy, tw - 2 * pad,
                        txt=num_token(t), role="bold")
            yy = (b[3] + t.px(5)) if b else yy
            if show_stars and yy + t.px(14) < y + th - pad:
                bb = w_stars(d, t, gt, pid, x + pad, yy)
                yy = bb[3] + t.px(6)
            if show_btn and yy + t.fs + t.px(18) < y + th - pad:
                w_button(d, t, gt, pid, x + pad, yy,
                         style=random.choice(["primary", "tonal", "secondary"]),
                         maxw=tw - 2 * pad, surround=sur)
        y += th + g


def compose_grid(d, t, gt, W, H, y0=0):
    ytop = navbar(d, t, gt, W, y0) if random.random() < .85 else y0
    m = t.gap + 2
    y = ytop + m
    r = random.random()
    if r < .4:
        bb = w_chip_row(d, t, gt, None, m, y, W - 2 * m, surround=t.bg)
        y = bb[3] + m
    elif r < .65:
        bb = w_breadcrumbs(d, t, gt, None, m, y, W - 2 * m)
        y = bb[3] + m
    bottom = H - m
    if random.random() < .35 and H - y > t.px(300):
        bottom = H - m - t.px(40)
    _tile_grid(d, t, gt, (m, y, W - m, bottom), surround=t.bg)
    if bottom < H - m:
        w_pagination(d, t, gt, None, max(m, W // 2 - t.px(110)),
                     bottom + t.px(6), t.px(240), surround=t.bg)


def compose_chat(d, t, gt, W, H, y0=0):
    """Messaging app: channel sidebar, alternating bubbles, input bar."""
    ytop = navbar(d, t, gt, W, y0) if random.random() < .7 else y0
    xl = (sidebar(d, t, gt, ytop, H, W, "left")
          if W >= t.px(880) and random.random() < .6 else 0)
    bar_h = t.px(56)
    by = H - bar_h
    d.rectangle((xl, by, W - 1, H - 1), fill=t.surface)
    div = t.border
    if not (visible(t.surface, t.bg) or visible(t.border, t.bg)):
        div = t.muted
    d.line([(xl, by), (W - 1, by)], fill=div)
    bid = gt.add("navbar", (xl, by, W, H), None, True)
    bx = xl + t.px(12)
    send_w = t.px(86)
    iw = W - bx - send_w - t.px(40)
    if iw > t.px(80):
        w_input(d, t, gt, bid, bx, by + (bar_h - t.fs - t.px(18)) // 2, iw,
                surround=t.surface,
                state=random.choice(["placeholder", "empty", "filled"]))
        w_button(d, t, gt, bid, bx + iw + t.px(10),
                 by + (bar_h - t.fs - t.px(20)) // 2, style="primary",
                 txt=words(t, 1), maxw=send_w, surround=t.surface)
    mx0 = xl + t.gap + 2 + t.px(44)  # avatar gutter
    mx1 = W - t.gap - 2 - t.px(20)
    if mx1 - mx0 < t.px(120):
        return
    # the conversation counterpart is one World person: every incoming
    # avatar carries their initial, and bubble {name}/{project} slots
    # resolve to the same recurring cast
    sender = random.choice(t.world["people"])
    y = ytop + t.gap + t.px(6)
    while y < by - t.px(70):
        outgoing = random.random() < .45
        if not outgoing and random.random() < .7:
            w_avatar(d, t, gt, None, xl + t.gap + 2, y, t.px(28),
                     initial=sender[0])
        y = w_msg_bubble(d, t, gt, None, mx0, mx1, y, outgoing, t.bg)


def _file_tree(d, t, gt, y0, H, W):
    """IDE-style tree sidebar: indented rows, expand chevrons."""
    w = t.px(random.choice([200, 224]))
    d.rectangle((0, y0, w - 1, H - 1), fill=t.surface)
    div = t.border
    if not (visible(t.surface, t.bg) or visible(div, t.bg)):
        div = t.muted
    d.line([(w - 1, y0), (w - 1, H - 1)], fill=div)
    sid = gt.add("panel", (0, y0, w, H), None, True)
    y = y0 + t.pad
    depth = 0
    n = random.randint(8, 14)
    active = random.randrange(n)
    pitch = t.px(24)
    for i in range(n):
        if y + pitch > H - t.px(4):
            break
        depth = max(0, min(4, depth + random.choice([-1, 0, 0, 0, 1, 1])))
        ix = t.px(10) + depth * t.px(14)
        row = (t.px(4), y, w - t.px(4), y + pitch)
        if i == active:
            rrect(d, t, row, fill=mix(t.accent, t.surface, .18),
                  radius=t.px(4))
            gt.add("button", row, sid, True)
        else:
            gt.add("button", row, sid, False)
        s = t.px(12)
        w_icon(d, t, gt, sid, ix, y + (pitch - s) // 2, s,
               kind="chevron_d" if random.random() < .35 else "grid",
               color=t.muted)
        w_label(d, t, gt, sid, ix + s + t.px(6),
                y + (pitch - t.fs_sm) // 2, w - ix - s - t.px(14),
                txt=phrase(t, "file", 1, cap=False), role="small",
                color=t.text if i == active else t.muted)
        y += pitch
    return w


def compose_editor(d, t, gt, W, H, y0=0):
    """IDE: optional menubar/toolbar chrome, tab strip, file tree, gutter
    line numbers, syntax-colored token runs. Code is pure ink (labels) - 
    dense m-head fuel with zero borders."""
    if random.random() < (.6 if t.era == "legacy" else .3):
        y0 = w_menubar(d, t, gt, W, y0)
        if random.random() < .5:
            y0 = w_toolbar(d, t, gt, W, y0)
    ytop = tabs(d, t, gt, W, y0)
    r = random.random()
    hbot = (w_statusbar(d, t, gt, W, H) if r < .35
            else footer(d, t, gt, W, H) if r < .7 else 0)
    xl = (_file_tree(d, t, gt, ytop, H - hbot, W)
          if W >= t.px(800) and random.random() < .7 else 0)
    ex0, ey0, ex1, ey1 = xl, ytop, W, H - hbot
    pane_sur = t.bg
    pid = None
    if visible(t.field, t.bg) and random.random() < .5:
        d.rectangle((ex0, ey0, ex1 - 1, ey1 - 1), fill=t.field)
        pid = gt.add("panel", (ex0, ey0, ex1, ey1), None, True)
        pane_sur = t.field
    gut = t.px(38)
    pitch = t.fs + t.px(6)
    nlines = max(0, min((ey1 - ey0 - 2 * t.px(8)) // pitch, 28))
    pal = [t.text, t.muted, t.accent, t.accent2, mix(t.accent, t.text, .5)]
    hl = random.randrange(nlines) if (nlines and random.random() < .35) else -1
    indent = 0
    y = ey0 + t.px(8)
    for i in range(nlines):
        if i == hl and visible(t.surface2, pane_sur):
            row = (ex0, y - t.px(2), ex1, y + pitch - t.px(2))
            d.rectangle((row[0], row[1], row[2] - 1, row[3] - 1),
                        fill=t.surface2)
            gt.add("panel", row, pid, True)  # current-line highlight bar
        num = str(i + 1)
        f = t.font_for(num, "small")
        nx = ex0 + gut - t.px(8) - f.getlength(num)
        d.text((nx, y), num, font=f, fill=mix(t.muted, pane_sur, .6))
        nb = d.textbbox((nx, y), num, font=f)
        gt.add("label", nb, pid, False, meta={"text": num})
        gt.ink(nb)
        indent = max(0, min(5, indent + random.choice([-1, -1, 0, 0, 0, 1, 1])))
        cx = ex0 + gut + indent * t.px(14)
        for _ in range(random.randint(1, 4)):
            b = draw_text(d, t, cx, y,
                          phrase(t, "code", random.randint(1, 2), cap=False),
                          "small", random.choice(pal),
                          maxw=ex1 - t.px(8) - cx)
            if b is None:
                break
            gt.add("label", b, pid, False, meta={"text": d.last_text})
            gt.ink(b)
            cx = b[2] + t.px(8)
        y += pitch


def compose_kanban(d, t, gt, W, H, y0=0):
    """Board: columns of stacked small cards - deep nesting + aligned
    same-size siblings."""
    ytop = navbar(d, t, gt, W, y0) if random.random() < .8 else y0
    m = t.gap + 2
    ncol = max(2, min(5, (W - m) // t.px(260)))
    g = t.gap
    cw = (W - 2 * m - (ncol - 1) * g) // ncol
    y0, y1 = ytop + m, H - m
    for c in range(ncol):
        x = m + c * (cw + g)
        cid, csur = None, t.bg
        if visible(t.surface2, t.bg) and random.random() < .7:
            rrect(d, t, (x, y0, x + cw, y1), fill=t.surface2, radius=t.radius)
            cid = gt.add("panel", (x, y0, x + cw, y1), None, True)
            csur = t.surface2
        elif visible(t.border, t.bg):
            rrect(d, t, (x, y0, x + cw, y1), outline=t.border,
                  width=max(1, t.panel_bw or t.bw), radius=t.radius)
            cid = gt.add("panel", (x, y0, x + cw, y1), None, True)
        pad = t.px(8)
        yy = y0 + pad
        b = w_label(d, t, gt, cid, x + pad, yy, cw - 2 * pad - t.px(44),
                    txt=phrase(t, "heading", random.randint(1, 2)),
                    role="bold")
        if b and random.random() < .5:
            w_badge(d, t, gt, cid, b[2] + t.px(8), yy,
                    maxw=x + cw - pad - b[2] - t.px(8),
                    txt=str(random.randint(1, 24)), surround=csur)
        yy = (b[3] + t.px(8)) if b else yy + t.px(20)
        while yy + t.px(70) < y1 - pad:
            ch_ = min(t.px(random.randint(70, 130)), y1 - pad - yy)
            pid, sur = _panel_paint(d, t, gt, (x + pad, yy, x + cw - pad,
                                               yy + ch_), cid, csur)
            cpad = t.px(8)
            cy = yy + cpad
            b = w_label(d, t, gt, pid, x + pad + cpad, cy,
                        cw - 2 * pad - 2 * cpad,
                        txt=words(t, random.randint(2, 4)))
            cy = (b[3] + t.px(5)) if b else cy + t.px(14)
            if random.random() < .6 and cy + t.fs_sm < yy + ch_ - cpad:
                b = w_label(d, t, gt, pid, x + pad + cpad, cy,
                            cw - 2 * pad - 2 * cpad,
                            txt=words(t, random.randint(3, 6), cap=False),
                            role="small", color=t.muted)
                cy = (b[3] + t.px(5)) if b else cy
            if random.random() < .5 and cy + t.px(22) < yy + ch_ - cpad:
                w_badge(d, t, gt, pid, x + pad + cpad, cy,
                        maxw=cw - 2 * pad - 2 * cpad, surround=sur)
            if random.random() < .4:
                s = t.px(22)
                w_avatar(d, t, gt, pid, x + cw - pad - cpad - s,
                         yy + ch_ - cpad - s, s)
            yy += ch_ + t.px(8)
            if random.random() < .25:
                break


def compose_calendar(d, t, gt, W, H, y0=0):
    """Month grid: fully drawn cell lattice - dense aligned corner/edge
    supervision; event chips inside cells."""
    ytop = navbar(d, t, gt, W, y0) if random.random() < .7 else y0
    m = t.gap + 2
    ty = ytop + m
    w_label(d, t, gt, None, m, ty, t.px(220),
            txt=f"{random.choice(MONTHS)} {random.randint(2019, 2026)}",
            role="heading")
    s = t.px(16)
    w_icon(d, t, gt, None, W - m - 2 * s - t.px(10), ty + t.px(2), s,
           kind="chevron_l")
    w_icon(d, t, gt, None, W - m - s, ty + t.px(2), s, kind="chevron_r")
    gy0 = ty + t.px(34)
    hh = t.fs_sm + t.px(10)
    cellw = (W - 2 * m) // 7
    cellh = t.px(random.choice([72, 88, 104]))
    nrows = max(0, min(6, (H - m - gy0 - hh) // cellh))
    if cellw < t.px(44) or nrows < 3:
        card(d, t, gt, (m, gy0, W - m, H - m))
        return
    gx1 = m + 7 * cellw
    gy1 = gy0 + hh + nrows * cellh
    sheet_fill = t.surface if visible(t.surface, t.bg) else None
    if sheet_fill:
        d.rectangle((m, gy0, gx1 - 1, gy1 - 1), fill=sheet_fill)
    line_col = t.border
    if not visible(line_col, sheet_fill or t.bg):
        line_col = t.muted
    cell_sur = sheet_fill or t.bg
    today = (random.randrange(nrows), random.randrange(7))
    tfill = mix(t.accent, cell_sur, .12)
    if not visible(tfill, cell_sur):
        tfill = mix(t.accent, cell_sur, .3)
    pid = gt.add("panel", (m, gy0, gx1, gy1), None, True)
    ys = gy0 + hh
    r0, c0 = today
    d.rectangle((m + c0 * cellw, ys + r0 * cellh,
                 m + (c0 + 1) * cellw - 1, ys + (r0 + 1) * cellh - 1),
                fill=tfill)
    # lattice AFTER fills so cell boundaries are never painted over; the
    # bottom/right edges come from the outer outline (inclusive convention)
    d.rectangle((m, gy0, gx1 - 1, gy1 - 1), outline=line_col,
                width=max(1, t.bw))
    for r in range(nrows):
        d.line([(m, ys + r * cellh), (gx1 - 1, ys + r * cellh)],
               fill=line_col)
    for c in range(1, 7):
        d.line([(m + c * cellw, gy0), (m + c * cellw, gy1 - 1)],
               fill=line_col)
    for c in range(7):  # day names
        w_label(d, t, gt, pid, m + c * cellw + t.px(6),
                gy0 + (hh - t.fs_sm) // 2, cellw - t.px(10),
                txt=words(t, 1), role="small", color=t.muted)
    day = 1
    for r in range(nrows):
        for c in range(7):
            cell = (m + c * cellw, ys + r * cellh,
                    m + (c + 1) * cellw, ys + (r + 1) * cellh)
            cid = gt.add("panel", cell, pid, True)
            w_label(d, t, gt, cid, cell[0] + t.px(6), cell[1] + t.px(4),
                    t.px(30), txt=str((day - 1) % 31 + 1), role="small",
                    color=t.muted)
            day += 1
            if random.random() < .22 and cellh >= t.px(60):
                w_badge(d, t, gt, cid, cell[0] + t.px(5),
                        cell[1] + t.px(8) + t.fs_sm + t.px(6),
                        maxw=cellw - t.px(10),
                        surround=tfill if (r, c) == today else cell_sur)


def compose_player(d, t, gt, W, H, y0=0):
    """Media app: content grid or track list + bottom player bar with
    transport icons, scrub slider, time labels. Optional menubar chrome
    (desktop media players)."""
    if random.random() < (.5 if t.era == "legacy" else .3):
        y0 = w_menubar(d, t, gt, W, y0)
    ytop = navbar(d, t, gt, W, y0) if random.random() < .8 else y0
    bar_h = t.px(64)
    by = H - bar_h
    m = t.gap + 2
    if random.random() < .5:
        _tile_grid(d, t, gt, (m, ytop + m, W - m, by - m), surround=t.bg)
    else:
        list_card(d, t, gt, (m, ytop + m, W - m, by - m))
    d.rectangle((0, by, W - 1, H - 1), fill=t.surface)
    div = t.border
    if not (visible(t.surface, t.bg) or visible(div, t.bg)):
        div = t.muted
    d.line([(0, by), (W - 1, by)], fill=div)
    bid = gt.add("navbar", (0, by, W, H), None, True)
    s = t.px(44)
    w_image(d, t, gt, bid, t.px(10), by + (bar_h - s) // 2, s, s,
            surround=t.surface)
    tx = t.px(10) + s + t.px(10)
    b = w_label(d, t, gt, bid, tx, by + t.px(10), t.px(160),
                txt=phrase(t, "product", random.randint(1, 3)))
    w_label(d, t, gt, bid, tx, (b[3] + t.px(3)) if b else by + t.px(28),
            t.px(160), txt=words(t, random.randint(1, 2), cap=False),
            role="small", color=t.muted)
    ic = t.px(18)
    cx = W // 2 - 2 * t.px(30)
    for kind in ("chevron_l", "play", "chevron_r"):
        w_icon(d, t, gt, bid, cx, by + t.px(8), ic, kind=kind, color=t.text)
        cx += t.px(30) + (t.px(8) if kind == "play" else 0)
    sw = min(t.px(360), W // 3)
    sx = W // 2 - sw // 2
    if sx > tx + t.px(170):
        w_label(d, t, gt, bid, sx - t.px(42), by + bar_h - t.px(24), t.px(38),
                txt=f"{random.randint(0, 9)}:{random.randint(0, 59):02d}",
                role="small", color=t.muted)
        w_slider(d, t, gt, bid, sx, by + bar_h - t.px(28), sw)
        w_label(d, t, gt, bid, sx + sw + t.px(6), by + bar_h - t.px(24),
                t.px(38),
                txt=f"{random.randint(0, 9)}:{random.randint(0, 59):02d}",
                role="small", color=t.muted)


def compose_landing(d, t, gt, W, H, y0=0):
    """Marketing landing page: hero (display heading, subtitle, CTA pair,
    hero image), feature columns, optional pricing-card row (3 aligned
    cards - frankenbox fuel), footer; cookie banner in RESERVED space
    (content never reaches into the strip)."""
    bottom = H
    if random.random() < .5:
        if random.random() < .25:
            y0 = w_cookie_banner(d, t, gt, W, H, y0=y0, top=True)
        else:
            bottom = w_cookie_banner(d, t, gt, W, H)
    ytop = navbar(d, t, gt, W, y0) if random.random() < .75 else y0
    m = t.gap + 2
    y = ytop + t.px(random.randint(24, 48))
    hero_img = W >= t.px(760) and random.random() < .7
    tx0 = m + t.px(10)
    tw = int(W * (.5 if hero_img else .8)) - tx0
    b = draw_text(d, t, tx0, y, phrase(t, "heading", random.randint(2, 4)),
                  "display", t.text, maxw=tw)
    hy = y + t.px(10)
    if b:
        gt.add("label", b, None, False, meta={"text": d.last_text})
        gt.ink(b)
        hy = b[3] + t.px(10)
    for _ in range(random.randint(1, 2)):  # subtitle lines
        b2 = w_label(d, t, gt, None, tx0, hy, tw,
                     txt=words(t, random.randint(5, 10), cap=False),
                     color=t.muted)
        if b2 is None:
            break
        hy = b2[3] + t.px(6)
    hy += t.px(8)
    if hy + t.fs + t.px(24) < bottom - m:  # CTA pair
        bb = w_button(d, t, gt, None, tx0, hy, style="primary",
                      maxw=min(tw, t.px(180)), surround=t.bg)
        if bb[2] + t.px(8) < tx0 + tw - t.px(50):
            w_button(d, t, gt, None, bb[2] + t.px(8), hy,
                     style=random.choice(["ghost", "secondary"]),
                     maxw=tx0 + tw - bb[2] - t.px(8), surround=t.bg)
        hy = bb[3]
    if hero_img:
        ix0 = int(W * .55)
        ih = min(max(hy - y, t.px(140)), bottom - m - y)
        if W - m - ix0 >= t.px(120) and ih >= t.px(80):
            w_image(d, t, gt, None, ix0, y, W - m - ix0, ih, surround=t.bg)
            hy = max(hy, y + ih)
    y = hy + t.px(random.randint(20, 40))
    ncols = 3 if W >= t.px(560) else 1
    cw = (W - 2 * m - (ncols - 1) * t.gap) // ncols
    if random.random() < .8 and y + t.px(80) < bottom - m and cw >= t.px(120):
        fy_max = y  # feature columns: icon + heading + copy
        for c in range(ncols):
            x = m + c * (cw + t.gap)
            s = t.px(22)
            w_icon(d, t, gt, None, x, y, s, color=t.accent)
            fy = y + s + t.px(8)
            b = w_label(d, t, gt, None, x, fy, cw - t.px(8),
                        txt=phrase(t, "heading", random.randint(1, 2)),
                        role="bold")
            fy = (b[3] + t.px(6)) if b else fy + t.px(14)
            for _ in range(random.randint(1, 3)):
                if fy + t.fs_sm + t.px(4) > bottom - m:
                    break
                b = w_label(d, t, gt, None, x, fy, cw - t.px(8),
                            txt=words(t, random.randint(4, 8), cap=False),
                            role="small", color=t.muted)
                if b is None:
                    break
                fy = b[3] + t.px(6)
            fy_max = max(fy_max, fy)
        y = fy_max + t.px(random.randint(16, 32))
    if random.random() < .5 and bottom - m - y >= t.px(170) and W >= t.px(560):
        ph = min(bottom - m - y, t.px(random.randint(170, 230)))
        pw = (W - 2 * m - 2 * t.gap) // 3  # 3 aligned pricing cards
        for c in range(3):
            x = m + c * (pw + t.gap)
            pid, sur = _panel_paint(d, t, gt, (x, y, x + pw, y + ph), None,
                                    t.bg)
            pad = max(t.px(8), t.pad // 2)
            py_ = y + pad
            b = w_label(d, t, gt, pid, x + pad, py_, pw - 2 * pad - t.px(58),
                        txt=phrase(t, "product", random.randint(1, 2)),
                        role="bold")
            py_ = (b[3] + t.px(6)) if b else py_ + t.px(16)
            if c == 1 and random.random() < .7:
                w_badge(d, t, gt, pid, x + pw - pad - t.px(56), y + pad,
                        maxw=t.px(56), surround=sur)
            b = draw_text(d, t, x + pad, py_, f"${random.randint(5, 99)}",
                          "display", t.text)
            if b:
                gt.add("label", b, pid, False, meta={"text": d.last_text})
                gt.ink(b)
                py_ = b[3] + t.px(8)
            for _ in range(random.randint(1, 3)):
                if py_ + t.fs_sm + t.px(4) > y + ph - pad - t.px(30):
                    break
                b = w_label(d, t, gt, pid, x + pad, py_, pw - 2 * pad,
                            txt=words(t, random.randint(2, 4), cap=False),
                            role="small", color=t.muted)
                if b is None:
                    break
                py_ = b[3] + t.px(6)
            if py_ + t.fs + t.px(18) < y + ph - pad + t.px(2):
                w_button(d, t, gt, pid, x + pad,
                         y + ph - pad - (t.fs + t.px(20)),
                         style="primary" if c == 1 else "secondary",
                         maxw=pw - 2 * pad, surround=sur)
        y += ph + m
    if random.random() < .4 and y < bottom - t.px(70):
        footer(d, t, gt, W, bottom)


def compose_email(d, t, gt, W, H, y0=0):
    """Mail client: folder sidebar, message list, reading pane (subject
    heading, meta row, body paragraphs as pure ink, attachment chips)."""
    y = y0
    hbot = 0
    if random.random() < (.55 if t.era == "legacy" else .25):
        y = w_menubar(d, t, gt, W, y)
        if random.random() < .6:
            y = w_toolbar(d, t, gt, W, y)
        if random.random() < .4:
            hbot = w_statusbar(d, t, gt, W, H)
    elif random.random() < .7:
        y = navbar(d, t, gt, W, y)
    H_ = H - hbot
    xl = (sidebar(d, t, gt, y, H_, W, "left")
          if W >= t.px(900) and random.random() < .7 else 0)
    m = t.gap + 2
    lw = min(t.px(random.randint(260, 340)), int((W - xl) * .42))
    if W - xl - lw - 2 * m - t.gap < t.px(240):  # no room for a reading pane
        list_card(d, t, gt, (xl + m, y + m, W - m, H_ - m))
        return
    list_card(d, t, gt, (xl + m, y + m, xl + m + lw, H_ - m))
    rx = xl + m + lw + t.gap
    pid, sur = _panel_paint(d, t, gt, (rx, y + m, W - m, H_ - m), None, t.bg)
    px_ = rx + t.pad
    pw_ = W - m - t.pad - px_
    ry = y + m + t.pad
    b = w_label(d, t, gt, pid, px_, ry, pw_,
                txt=phrase(t, "heading", random.randint(2, 4)),
                role="heading")
    ry = (b[3] + t.px(8)) if b else ry + t.px(20)
    s = t.px(26)  # meta row: avatar + sender + time
    person = random.choice(t.world["people"])  # avatar initial matches
    w_avatar(d, t, gt, pid, px_, ry, s, initial=person[0])
    w_label(d, t, gt, pid, px_ + s + t.px(8), ry + t.px(3),
            pw_ - s - t.px(86),
            txt=(world_email(t, person) if random.random() < .6
                 else f"{person} <{world_email(t, person)}>"),
            role="small")
    w_label(d, t, gt, pid, W - m - t.pad - t.px(70), ry + t.px(3), t.px(68),
            txt=num_token(t), role="small", color=t.muted)
    ry += s + t.px(10)
    if random.random() < .6:  # rule under the header: free-standing, NO GT
        d.line([(px_, ry), (W - m - t.pad - 1, ry)],
               fill=mix(t.border, sur, .6))
        ry += t.px(10)
    y_lim = H_ - m - t.pad - t.px(30)
    for _ in range(random.randint(1, 3)):  # wrapped body paragraphs (ink)
        col = t.text if random.random() < .7 else t.muted
        wrapw = int(pw_ * random.uniform(.85, 1.0))
        done = False
        for ln in paragraph_lines(t, t.font, wrapw):
            if ry + t.fs + t.px(6) > y_lim:
                done = True
                break
            b = w_label(d, t, gt, pid, px_, ry, wrapw, txt=ln, color=col)
            if b is None:
                done = True
                break
            # each line is its own label/ink; >= px(6) gap keeps blobs apart
            ry = b[3] + t.px(6)
        if done:
            break
        ry += t.px(8)  # paragraph break
    ry += t.px(8)
    if random.random() < .6 and ry + t.px(26) < H_ - m - t.pad:
        w_chip_row(d, t, gt, pid, px_, ry, pw_, surround=sur)  # attachments


_WIZ_NAV = {"latin": ("Back", ("Next", "Continue", "Finish")),
            "cyrillic": ("Назад", ("Далее", "Продолжить", "Готово")),
            "greek": ("Πίσω", ("Επόμενο", "Συνέχεια", "Τέλος"))}


def compose_wizard(d, t, gt, W, H, y0=0):
    """Setup-wizard dialog: stepper header, short form, Back/Next row
    bottom-right (fit-guarded)."""
    if random.random() < .3:
        y0 = navbar(d, t, gt, W, y0)
    cw = min(W - 2 * t.pad, t.px(random.randint(420, 620)))
    ch = min(H - y0 - 2 * t.pad, t.px(random.randint(320, 460)))
    x0 = (W - cw) // 2
    cy0 = y0 + max(t.pad, int((H - y0 - ch) * random.uniform(.15, .4)))
    pid = _hero_panel(d, t, gt, (x0, cy0, x0 + cw, cy0 + ch))
    pad = max(t.pad, t.px(14))
    x, y = x0 + pad, cy0 + pad
    w = cw - 2 * pad
    y = w_stepper(d, t, gt, pid, x, y, w, surround=t.surface) + t.px(10)
    if random.random() < .7:
        b = w_label(d, t, gt, pid, x, y, w,
                    txt=phrase(t, "heading", random.randint(1, 3)),
                    role="heading")
        y = (b[3] + t.gap) if b else y
    yb = cy0 + ch - pad - (t.fs + t.px(20))  # button row top
    for _ in range(random.randint(2, 4)):
        if y + 2 * t.fs + t.px(30) > yb - t.px(4):
            break
        b = w_label(d, t, gt, pid, x, y, w,
                    txt=phrase(t, "settings", random.randint(1, 2)),
                    role="small", color=t.muted)
        y = (b[3] + t.px(5)) if b else y
        bb = w_input(d, t, gt, pid, x, y, w, surround=t.surface,
                     dropdown=random.random() < .2)
        y = bb[3] + t.gap
    back, nxts = _WIZ_NAV.get(t.locale, _WIZ_NAV["latin"])
    nxt = random.choice(nxts)
    nw = int(t.font_for(nxt, "button").getlength(nxt)) + 2 * t.px(18)
    bx = x0 + cw - pad - nw
    if bx > x0 + pad and yb > y - t.px(2):
        bb = w_button(d, t, gt, pid, bx, yb, style="primary", txt=nxt,
                      maxw=nw)
        bw_ = int(t.font_for(back, "button").getlength(back)) + 2 * t.px(18)
        if bb[0] - t.px(6) - bw_ > x0 + pad:
            w_button(d, t, gt, pid, bb[0] - t.px(6) - bw_, yb,
                     style=random.choice(("ghost", "secondary")),
                     txt=back, maxw=bw_)


def compose_filemgr(d, t, gt, W, H, y0=0):
    """File manager: menubar, toolbar, breadcrumb path, details table with
    file names, status bar - the native-desktop chrome stack."""
    y = y0
    if random.random() < (.85 if t.era == "legacy" else .6):
        y = w_menubar(d, t, gt, W, y)
    y = w_toolbar(d, t, gt, W, y)
    hbot = w_statusbar(d, t, gt, W, H) if random.random() < .85 else 0
    H_ = H - hbot
    m = t.gap + 2
    xl = (_file_tree(d, t, gt, y, H_, W)
          if W >= t.px(880) and random.random() < .45 else 0)
    by = y + m
    bb = w_breadcrumbs(d, t, gt, None, xl + m, by, W - xl - 2 * m)
    by = bb[3] + m
    w_table(d, t, gt, (xl + m, by, W - m, H_ - m), ctx="file")


def compose_terminal(d, t, gt, W, H, y0=0):
    """Terminal/console: dark monospace panel (probed mono family), prompt
    and output lines as pure borderless ink (m-head fuel), block cursor."""
    fam = random.choice(MONO_POOL) if MONO_POOL else t.family
    fmono = load_font(t.fs, False, fam)
    full = random.random() < .4
    m = 0 if full else t.gap + 2
    rect = (m, y0 + m, W - m, H - m)
    hue = random.uniform(0, 360)
    fill = hsl(hue, random.uniform(.03, .15), random.uniform(.04, .12))
    pid = None
    if full:
        # full-bleed: the terminal IS the screen background; registering a
        # full-canvas box would claim 4 undrawn (off-canvas) sides - no GT
        d.rectangle((rect[0], rect[1], rect[2] - 1, rect[3] - 1), fill=fill)
    else:
        if not visible(fill, t.bg):
            alt = hsl(hue, .10, .17)
            if visible(alt, t.bg):
                fill = alt
        d.rectangle((rect[0], rect[1], rect[2] - 1, rect[3] - 1), fill=fill)
        if not visible(fill, t.bg):  # boundary must be genuinely drawn
            oc = next((c for c in (t.border, t.muted, t.text)
                       if visible(c, t.bg)), t.text)
            d.rectangle((rect[0], rect[1], rect[2] - 1, rect[3] - 1),
                        outline=oc, width=max(1, t.bw))
        pid = gt.add("panel", rect, None, True)
    fg = hsl(hue, random.uniform(0, .08), random.uniform(.78, .92))
    pal = [fg, mix(fg, fill, .45), hsl(120, .45, .65), hsl(190, .55, .65),
           hsl(35, .65, .62), hsl(300, .40, .70)]
    prompt_col = random.choice(pal[2:5])
    pad = t.px(10)
    pitch = t.fs + t.px(6)
    x0_, y_ = rect[0] + pad, rect[1] + pad
    nlines = max(0, min((rect[3] - pad - y_) // pitch - 1, 30))
    for i in range(nlines):
        cx = x0_
        is_prompt = random.random() < .35 or i == 0
        if is_prompt:
            ps = random.choice(("$", ">", "user@host:~$", "~/project $", "#"))
            d.text((cx, y_), ps, font=fmono, fill=prompt_col)
            bb = d.textbbox((cx, y_), ps, font=fmono)
            gt.add("label", bb, pid, False, meta={"text": ps})
            gt.ink(bb)
            cx = bb[2] + t.px(8)
            runs = random.randint(1, 3)
        else:
            runs = random.randint(1, 4)
            if random.random() < .4:
                cx += t.px(random.choice([14, 28]))
        for _ in range(runs):
            s0 = phrase(t, "code" if random.random() < .7 else "file",
                        random.randint(1, 2), cap=False)
            col = (random.choice([fg, pal[3], pal[4]]) if is_prompt
                   else random.choice(pal[:4]))
            s0 = fit_text(fmono, s0, rect[2] - pad - cx)
            if not s0:
                break
            d.text((cx, y_), s0, font=fmono, fill=col)
            bb = d.textbbox((cx, y_), s0, font=fmono)
            if bb[2] > bb[0] and bb[3] > bb[1]:
                gt.add("label", bb, pid, False, meta={"text": s0})
                gt.ink(bb)
            cx = bb[2] + t.px(8)
        y_ += pitch
    if y_ + pitch <= rect[3] - pad:  # fresh prompt + block cursor
        ps = random.choice(("$", ">", "~$"))
        d.text((x0_, y_), ps, font=fmono, fill=prompt_col)
        bb = d.textbbox((x0_, y_), ps, font=fmono)
        gt.add("label", bb, pid, False, meta={"text": ps})
        gt.ink(bb)
        cw_ = max(3, int(fmono.getlength("M")))
        cb = (bb[2] + t.px(6), y_, bb[2] + t.px(6) + cw_, y_ + max(6, t.fs))
        d.rectangle((cb[0], cb[1], cb[2] - 1, cb[3] - 1), fill=fg)
        gt.add("icon", cb, pid, False)
        gt.ink(cb)


_COL_LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]


def _spreadsheet_tabs(d, t, gt, x0, x1, ty, th):
    """Sheet-name tab strip (Sheet1, Sheet2, ...): each tab is a 'button' hit
    target. The active tab gets a guarded fill (its full box boundary is
    genuinely drawn -> border=True); inactive tabs are ink-only
    (border=False), like inactive editor tabs."""
    if ty <= 0 or th < t.px(12) or x1 - x0 < t.px(60):
        return
    sur = t.bg
    fill = t.surface if visible(t.surface, sur) else None
    if fill is None and visible(t.surface2, sur):
        fill = t.surface2
    active = random.randrange(4) if random.random() < .9 else -1
    x = x0 + t.px(4)
    for i in range(random.randint(3, 6)):
        name = f"Sheet{i + 1}" if random.random() < .6 else words(t, 1)
        f = t.font_for(name, "small")
        tw = int(f.getlength(name, direction=t.direction(name)))
        tabw = tw + t.px(18)
        if x + tabw > x1 - t.px(4):
            break
        box = (x, ty, x + tabw, ty + th)
        if i == active and fill is not None:
            d.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=fill)
            # accent underline marks the active sheet; the full fill boundary
            # already makes this a genuinely bordered box
            uc = t.accent if visible(t.accent, fill) else t.text
            d.rectangle((box[0], box[3] - max(1, t.bw + 1), box[2] - 1,
                         box[3] - 1), fill=uc)
            gt.add("button", box, None, True, meta={"text": name})
            col = t.text
        else:
            gt.add("button", box, None, False, meta={"text": name})
            col = t.muted if visible(t.muted, sur) else t.text
        b = draw_text(d, t, x + t.px(9), ty + (th - t.fs_sm) // 2 - 1, name,
                      "small", col)
        if b:
            gt.ink(b)
        x += tabw + t.px(3)


def compose_spreadsheet(d, t, gt, W, H, y0=0):
    """Spreadsheet (Excel / Google Sheets): a menubar, a formula-bar row
    (small cell-reference input + wide formula input), a worksheet whose
    column-header band (A,B,C...), row-number gutter (1,2,3...) and cell grid
    are one fully drawn lattice - every cell is a genuinely bounded box, so
    every cell registers 'panel' border=True (calendar-lattice pattern: fills
    first, lattice lines on top, never painted over). Some cells hold numeric
    or short text values (labels). Bottom: sheet-name tabs (buttons) over a
    status bar. Numbers stay Latin."""
    # --- top chrome: menubar (+ optional toolbar) ---
    y = w_menubar(d, t, gt, W, y0)
    if random.random() < (.7 if t.era == "legacy" else .5):
        y = w_toolbar(d, t, gt, W, y)

    # --- formula bar: small cell-ref input + wide formula input, on bg ---
    fb_h = t.fs + t.px(18)
    fy = y + t.px(4)
    m = t.gap + 2
    ref_w = min(t.px(random.randint(64, 92)), W // 8)
    ref = f"{random.choice(_COL_LETTERS)}{random.randint(1, 99)}"
    w_input(d, t, gt, None, m, fy, ref_w, surround=t.bg, style="outline",
            state="filled", txt=ref)
    # tiny fx/function glyph between the two fields (free-standing ink, NO GT)
    gx = m + ref_w + t.px(6)
    gs = t.px(13)
    fcol = t.muted if visible(t.muted, t.bg) else t.text
    _icon_glyph(d, t, gx, fy + (fb_h - gs) // 2, gs, fcol, kind="search")
    fx0 = gx + gs + t.px(6)
    fxw = W - m - fx0
    if fxw > t.px(60):
        formula = (f"={random.choice(['SUM', 'AVERAGE', 'COUNT', 'IF', 'VLOOKUP'])}"
                   f"({random.choice(_COL_LETTERS)}{random.randint(1, 20)}:"
                   f"{random.choice(_COL_LETTERS)}{random.randint(21, 99)})"
                   if random.random() < .5
                   else phrase(t, "cell", random.randint(2, 4)))
        w_input(d, t, gt, None, fx0, fy, fxw, surround=t.bg, style="outline",
                state="filled", txt=formula)
    y = fy + fb_h + t.px(4)

    # --- bottom chrome: sheet tabs row + status bar (reserve their height) ---
    hbot = w_statusbar(d, t, gt, W, H) if random.random() < .85 else 0
    tab_h = t.fs + t.px(14)
    tabs_top = H - hbot - tab_h
    grid_bottom = tabs_top - t.px(4)

    # --- worksheet lattice (header band + row gutter + data cells) ---
    gx0 = m
    gx1 = W - m
    gy0 = y
    gy1 = grid_bottom
    sheet_w = gx1 - gx0
    # sheet sits on bg; fill with a guarded surface so cell boundaries (drawn
    # in t.border below) have a real surround to contrast against
    sheet_fill = t.surface if visible(t.surface, t.bg) else None
    cell_sur = sheet_fill or t.bg
    # the lattice draws over BOTH the data-cell surround AND the surface2
    # header/gutter band; guard line_col against whichever surrounds it touches
    # so header/gutter cell sides cannot become invisible (review fix).
    _h2 = t.surface2 if visible(t.surface2, cell_sur) else cell_sur
    line_col = t.border
    if not (visible(line_col, cell_sur) and visible(line_col, _h2)):
        line_col = next((c for c in (t.muted, t.text)
                         if visible(c, cell_sur) and visible(c, _h2)), t.text)

    # Cells are chunky and the lattice is kept SPARSE (a desktop spreadsheet
    # at normal zoom, viewport above the fold). Large, few cells are what the
    # zero-param corner-pairing decode needs to recover an adjacent-cell grid:
    # a dense small-cell lattice shares corners the decode cannot disambiguate
    # (round-trip collapses). Header band and gutter match a data row, so every
    # registered cell stays comfortably large - same regime as the calendar.
    gutter_w = t.px(random.choice([72, 84, 96]))
    rh = t.px(random.choice([60, 68, 76, 84]))
    hh = rh                              # column-header band = one row tall
    cw = t.px(random.choice([128, 146, 168, 188]))
    ncol = max(1, (sheet_w - gutter_w) // cw)
    ncol = min(ncol, 7)                  # sparse lattice: cap columns
    nrow = min(max(0, (gy1 - gy0 - hh) // rh), 7)  # cap rows

    # too small to be a real worksheet -> fall back to a plain table
    if ncol < 3 or nrow < 3 or cw < t.px(44):
        w_table(d, t, gt, (gx0, gy0, gx1,
                           gy1 if gy1 > gy0 + t.px(120) else gy0 + t.px(120)))
        _spreadsheet_tabs(d, t, gt, gx0, gx1, tabs_top, tab_h)
        return

    grid_w = gutter_w + ncol * cw
    grid_h = hh + nrow * rh
    bx1 = gx0 + grid_w
    by1 = gy0 + grid_h

    if sheet_fill:
        d.rectangle((gx0, gy0, bx1 - 1, by1 - 1), fill=sheet_fill)

    # header band + gutter shading (classic grey corner header look); guarded
    head_fill = t.surface2 if visible(t.surface2, cell_sur) else None
    if head_fill:
        d.rectangle((gx0, gy0, bx1 - 1, gy0 + hh - 1), fill=head_fill)        # column-header band
        d.rectangle((gx0, gy0 + hh, gx0 + gutter_w - 1, by1 - 1),
                    fill=head_fill)                                            # row-number gutter

    # selected cell highlight (one data cell), painted before the lattice
    sel_r = random.randrange(nrow)
    sel_c = random.randrange(ncol)
    sel_fill = mix(t.accent, cell_sur, .14)
    if not visible(sel_fill, cell_sur):
        sel_fill = mix(t.accent, cell_sur, .32)
    scx = gx0 + gutter_w + sel_c * cw
    scy = gy0 + hh + sel_r * rh
    d.rectangle((scx, scy, scx + cw - 1, scy + rh - 1), fill=sel_fill)

    pid = gt.add("panel", (gx0, gy0, bx1, by1), None, True)

    # lattice AFTER fills: outer outline gives the inclusive bottom/right edges
    lw = max(1, t.bw)
    d.rectangle((gx0, gy0, bx1 - 1, by1 - 1), outline=line_col, width=lw)
    # horizontal rules: header/data boundary + each data row boundary
    d.line([(gx0, gy0 + hh), (bx1 - 1, gy0 + hh)], fill=line_col)
    for r in range(1, nrow):
        ly = gy0 + hh + r * rh
        if ly < by1 - 1:
            d.line([(gx0, ly), (bx1 - 1, ly)], fill=line_col)
    # vertical rules: gutter/data boundary + each column boundary
    d.line([(gx0 + gutter_w, gy0), (gx0 + gutter_w, by1 - 1)], fill=line_col)
    for c in range(1, ncol):
        lx = gx0 + gutter_w + c * cw
        if lx < bx1 - 1:
            d.line([(lx, gy0), (lx, by1 - 1)], fill=line_col)

    # column-header cells (A, B, C ...) - each fully bounded by the lattice
    for c in range(ncol):
        cell = (gx0 + gutter_w + c * cw, gy0,
                gx0 + gutter_w + (c + 1) * cw, gy0 + hh)
        cid = gt.add("panel", cell, pid, True)
        w_label(d, t, gt, cid, cell[0] + t.px(4),
                gy0 + (hh - t.fs_sm) // 2 - 1, cw - t.px(8),
                txt=_COL_LETTERS[c], role="small", color=t.muted)
    # corner box (top-left, above the gutter) - bounded by the lattice
    gt.add("panel", (gx0, gy0, gx0 + gutter_w, gy0 + hh), pid, True)

    # row-number gutter cells (1, 2, 3 ...) + data cells
    for r in range(nrow):
        ry0 = gy0 + hh + r * rh
        gcell = (gx0, ry0, gx0 + gutter_w, ry0 + rh)
        gid = gt.add("panel", gcell, pid, True)
        w_label(d, t, gt, gid, gx0 + t.px(3), ry0 + (rh - t.fs_sm) // 2 - 1,
                gutter_w - t.px(5), txt=str(r + 1), role="small",
                color=t.muted)
        for c in range(ncol):
            cx = gx0 + gutter_w + c * cw
            cell = (cx, ry0, cx + cw, ry0 + rh)
            cid = gt.add("panel", cell, pid, True)
            if random.random() < .42:  # ~half the cells carry a value
                if random.random() < .55:
                    val = num_token(t)
                else:
                    val = phrase(t, "cell", 1)
                w_label(d, t, gt, cid, cx + t.px(5),
                        ry0 + (rh - t.fs) // 2 - 1, cw - t.px(9),
                        txt=val, role="body",
                        color=t.text if c == 0 else t.muted)

    _spreadsheet_tabs(d, t, gt, gx0, gx1, tabs_top, tab_h)


def compose_mapapp(d, t, gt, W, H, y0=0):
    """Map / navigation app: a left results sidebar (search input + stacked
    place cards with name / address / rating) beside a large map canvas drawn
    as ONE w_image (the map IS the image). Optional floating zoom controls
    and pin icons sit OVER the map (interior children - nesting is signal)."""
    y = navbar(d, t, gt, W, y0) if random.random() < .6 else y0
    m = t.gap + 2
    # left sidebar panel: wide enough for a search box + result cards
    sw = min(t.px(random.randint(280, 360)), int((W - 2 * m - t.px(260)) * .9))
    sw = max(sw, t.px(240))
    srect = (m, y + m, m + sw, H - m)
    sid, ssur = _panel_paint(d, t, gt, srect, None, t.bg)
    pad = t.pad
    sx = srect[0] + pad
    sww = sw - 2 * pad
    sy = srect[1] + pad
    # search input at the top of the sidebar
    bb = w_input(d, t, gt, sid, sx, sy, sww, surround=ssur,
                 state="placeholder")
    sy = bb[3] + t.gap
    if random.random() < .5:  # results-count caption
        b = w_label(d, t, gt, sid, sx, sy, sww,
                    txt=phrase(t, "heading", random.randint(1, 2)),
                    role="small", color=t.muted)
        sy = (b[3] + t.px(6)) if b else sy
    # stacked result cards: name heading, muted address, star rating.
    # height holds heading + one address line + a star row comfortably
    ch = t.fs_h + t.fs_sm + t.px(16) + 2 * t.px(8) + t.px(4) + t.px(9)
    leading = random.random() < .45  # per-list: leading category icon or not
    nope = 0
    while sy + ch <= srect[3] - pad and nope < 14:
        sy += t.jitter(2)  # sloppy row rhythm (< the gap below, never overlaps)
        crect = (sx, sy, sx + sww, sy + ch)
        cid, csur = _panel_paint(d, t, gt, crect, sid, ssur)
        cpad = t.px(8)
        cx = crect[0] + cpad
        cy = crect[1] + cpad
        cw = sww - 2 * cpad
        if leading:  # leading place / category icon
            s = t.px(20)
            w_icon(d, t, gt, cid, cx, cy + t.px(1), s, color=t.accent)
            cx2, capw = cx + s + t.px(8), cw - s - t.px(8)
        else:
            cx2, capw = cx, cw
        b = w_label(d, t, gt, cid, cx2, cy, capw,
                    txt=phrase(t, "heading", random.randint(1, 3)),
                    role="bold")
        cy = (b[3] + t.px(4)) if b else cy + t.fs_h + t.px(4)
        # muted address line (street-like: corpus body, slot-filled)
        b = w_label(d, t, gt, cid, cx, cy, cw,
                    txt=phrase(t, "body", random.randint(3, 5), cap=False),
                    role="small", color=t.muted)
        cy = (b[3] + t.px(5)) if b else cy + t.fs_sm + t.px(5)
        if cy + t.px(14) <= crect[3] - cpad:  # rating row + optional count
            rb = w_stars(d, t, gt, cid, cx, cy)
            if random.random() < .55:  # review count / distance beside stars
                w_label(d, t, gt, cid, rb[2] + t.px(10), cy - t.px(1),
                        max(t.px(30), cw - (rb[2] - cx) - t.px(10)),
                        txt=num_token(t), role="small", color=t.muted)
        sy = crect[3] + t.gap
        nope += 1

    # right: the map canvas, one big image element (the map IS the image)
    mx = srect[2] + t.gap
    mrect = (mx, y + m, W - m, H - m)
    mw, mh = mrect[2] - mrect[0], mrect[3] - mrect[1]
    if mw < t.px(120) or mh < t.px(120):
        return
    map_box = w_image(d, t, gt, None, mrect[0], mrect[1], mw, mh,
                      surround=t.bg)
    mid = None
    for e in reversed(gt.el):  # the image we just registered
        if e["box"] == tuple(int(round(v)) for v in map_box):
            mid = e["id"]
            break

    # a few map pins over the canvas: borderless icon ink (no boundary claim),
    # parented to the map image - interior children, nesting is fine
    if random.random() < .85:
        for _ in range(random.randint(2, 6)):
            s = t.px(random.choice([16, 18, 22]))
            gx = mrect[0] + int(random.uniform(.08, .88) * (mw - s))
            gy = mrect[1] + int(random.uniform(.08, .80) * (mh - s))
            w_icon(d, t, gt, mid, gx, gy, s,
                   color=random.choice([t.accent, t.accent2]), kind="bell")

    # optional floating zoom controls: a small chrome surface (NO GT - like a
    # divider/toolbar separator, a deliberate hard negative) carrying two
    # zoom glyphs (plus / minus) as borderless icon ink - no boundary claimed
    if random.random() < .7 and mw > t.px(150) and mh > t.px(170):
        cwf = t.px(40)
        cell = t.px(40)
        chf = 2 * cell
        cxf = mrect[2] - t.px(14) - cwf
        cyf = mrect[3] - t.px(14) - chf
        # chrome surface for the controls (unregistered: belongs to no element)
        face = t.surface if t.tone == "light" else t.surface2
        rrect(d, t, (cxf, cyf, cxf + cwf, cyf + chf), fill=face,
              radius=min(t.radius, t.px(8)))
        gcol = t.muted if visible(t.muted, face) else t.text
        s = t.px(18)
        gx = cxf + (cwf - s) // 2
        w_icon(d, t, gt, mid, gx, cyf + (cell - s) // 2, s, color=gcol,
               kind="plus")
        # separator hairline between the two glyphs: NO GT (hard negative)
        sepc = t.border if visible(t.border, face) else t.muted
        d.line([(cxf + t.px(6), cyf + cell), (cxf + cwf - t.px(7), cyf + cell)],
               fill=sepc)
        # zoom-out minus: a single horizontal stroke = borderless icon ink
        my = cyf + cell + cell // 2
        w2 = max(1, t.px(2))
        d.line([(gx, my), (gx + s, my)], fill=gcol, width=w2)
        gt.add("icon", (gx, my - w2, gx + s + 1, my + w2 + 1), mid, False)
        gt.ink((gx, my - w2, gx + s + 1, my + w2 + 1))


def _round_ctrl(d, t, gt, par, cx, cy, r, icon_kind, fill, glyph_col,
                surround):
    """A round icon control on the conference bar. A disc's bounding-box
    corners are bare surround, so registering border=True would fabricate
    corner peaks on empty pixels (the w_avatar / pill-as-disc convention):
    the disc is painted as ink and the button is registered border=False,
    with the glyph adding more ink. ``fill`` is visibility-guarded against
    the bar surface only for realism - borderless elements carry no border
    audit. Returns the button box."""
    box = (int(cx - r), int(cy - r), int(cx + r), int(cy + r))
    if not visible(fill, surround):
        fill = mix(fill, t.text, .35)
    ellipse(d, t, box, fill=fill)
    s = max(t.px(12), int(r * 1.05))
    gx, gy = int(cx - s / 2), int(cy - s / 2)
    _icon_glyph(d, t, gx, gy, s, glyph_col, icon_kind)
    # the filled disc IS the element's ink (w_avatar convention): inking the
    # whole disc box makes the content-mask blob match the registered box, so
    # the borderless decode recovers it; corners stay bare surround (no border)
    gt.ink(box)
    gt.add("button", box, par, False, meta={"interactive": True})
    return box


def compose_conference(d, t, gt, W, H, y0=0):
    """Video conference call: a grid of 2-9 participant tiles filling most of
    the screen (each a ``w_image`` fill with a name label near the bottom-left
    and an occasional muted-mic icon), plus a centered bottom control bar (a
    ``panel``) of round icon buttons (mute / camera / share / participants /
    chat) ending in an accent end-call button."""
    ytop = navbar(d, t, gt, W, y0) if random.random() < .55 else y0
    m = t.gap + 2
    bar_h = t.px(random.choice([72, 80, 88]))
    bar_gap = t.px(14)
    grid_bottom = H - bar_h - bar_gap

    # --- participant tile grid (uniform siblings in both axes) ------------
    n = random.randint(2, 9)
    # near-square row/col split that holds n tiles
    cols = max(1, min(n, int(math.ceil(math.sqrt(n)))))
    rows = int(math.ceil(n / cols))
    gx0, gy0 = m, ytop + m
    gx1, gy1 = W - m, grid_bottom
    g = t.gap
    tw = (gx1 - gx0 - (cols - 1) * g) // cols
    th = (gy1 - gy0 - (rows - 1) * g) // rows
    people = t.world.get("people") or []
    mic_p = random.uniform(.2, .5)
    placed = 0
    for ri in range(rows):
        in_row = min(cols, n - ri * cols)
        # center a short remainder row for a realistic gallery layout
        row_w = in_row * tw + max(0, in_row - 1) * g
        row_x0 = gx0 + ((gx1 - gx0) - row_w) // 2 if in_row < cols else gx0
        for ci in range(in_row):
            x = row_x0 + ci * (tw + g)
            yy = gy0 + ri * (th + g)
            placed += 1
            if tw < t.px(60) or th < t.px(50):
                continue
            w_image(d, t, gt, None, x, yy, tw, th, surround=t.bg)
            # name plate near the bottom-left: a soft dark scrim (unowned
            # decoration, NO GT) so the light label reads on any tile fill
            lab_h = t.fs + t.px(8)
            scrim_w = min(tw - t.px(10),
                          t.px(random.choice([110, 140, 170])))
            sx0 = x + t.px(6)
            sy0 = yy + th - lab_h - t.px(6)
            if sy0 > yy + t.px(4) and scrim_w > t.px(40):
                _poster_shape(d, t, (sx0, sy0, sx0 + scrim_w, sy0 + lab_h),
                              hsl(0, 0, .08), random.uniform(.40, .58),
                              circle=False)
                nm = (random.choice(people)
                      if people and random.random() < .85
                      else words(t, random.randint(1, 2)))
                w_label(d, t, gt, None, sx0 + t.px(6),
                        sy0 + (lab_h - t.fs) // 2 - 1,
                        scrim_w - t.px(12), txt=nm, role="small",
                        color=hsl(0, 0, .97))
            # occasional muted-mic indicator, bottom-right of the tile
            if random.random() < mic_p:
                ic = t.px(16)
                w_icon(d, t, gt, None, x + tw - ic - t.px(6),
                       yy + th - ic - t.px(6), ic, kind="x",
                       color=hsl(0, 0, .95))

    # --- centered bottom control bar (a panel of round controls) ----------
    n_btn = 6  # mute, camera, share, participants, chat, end-call
    pad = t.px(14)
    r = t.px(20)
    pitch = 2 * r + t.px(random.choice([14, 18, 22]))
    bar_w = min(W - 2 * m, n_btn * pitch + 2 * pad)
    bx0 = (W - bar_w) // 2
    by = grid_bottom + bar_gap
    by1 = min(H - m, by + bar_h)
    bar = (bx0, by, bx0 + bar_w, by1)
    # panel surface: boundary visibility-guarded against the page background
    radius = min(t.radius, (by1 - by) // 2)
    outlined = False
    if visible(t.surface, t.bg):
        bar_fill = t.surface
        rrect(d, t, bar, fill=bar_fill, radius=radius)
    elif visible(t.surface2, t.bg):
        bar_fill = t.surface2
        rrect(d, t, bar, fill=bar_fill, radius=radius)
    else:
        oc = next((c for c in (t.border, t.muted, t.text)
                   if visible(c, t.bg)), t.text)
        rrect(d, t, bar, outline=oc, width=max(1, t.bw), radius=radius)
        bar_fill = t.bg
        outlined = True
    bid = gt.add("panel", bar, None, True)
    bar_sur = bar_fill

    cy = (by + by1) // 2
    ctrl_fill = t.surface2 if bar_sur != t.surface2 else t.field
    ctrls = ["x", "grid", "arrow_r", "user", "menu"]  # mute/cam/share/ppl/chat
    used = bar_w - 2 * pad
    step = used / n_btn
    cx = bx0 + pad + step / 2
    for kind in ctrls:
        _round_ctrl(d, t, gt, bid, cx, cy, r, kind, ctrl_fill, t.text, bar_sur)
        cx += step
    # accent end-call control (red phone-down -> 'x' glyph on the accent disc)
    end_fill = t.accent2 if random.random() < .7 else t.accent
    if not visible(end_fill, bar_sur):
        end_fill = t.accent if visible(t.accent, bar_sur) else t.text
    _round_ctrl(d, t, gt, bid, cx, cy, r, "x", end_fill, t.accent_text,
                bar_sur)


def _relative_time(t) -> str:
    """Short social-feed timestamp ('3h', 'Apr 12', 'Just now')."""
    r = random.random()
    if r < .45:
        unit = random.choice(["m", "h", "d", "w"])
        return f"{random.randint(1, 23)}{unit}"
    if r < .60:
        return random.choice(["Just now", "Yesterday"])
    y, mo = t.world["year"], random.randint(t.world["m0"], t.world["m1"])
    dd = random.randint(1, 28)
    return f"{MONTHS[mo - 1]} {dd}"


def _social_post(d, t, gt, x, y, w, sender, surround=None):
    """One feed post: a card panel with an avatar+name+timestamp header,
    a body paragraph, an optional image, and an icon-button action bar with
    small count labels. Returns the y of the post's bottom edge."""
    surround = surround or t.bg
    pad = max(t.px(10), t.pad)
    av = t.px(36)
    head_h = max(av, t.fs + t.fs_sm + t.px(6))
    # measure body / image so the panel height is known before painting it
    body_w = w - 2 * pad
    body_lines = paragraph_lines(t, t.font, body_w,
                                 n_sentences=random.randint(1, 3))
    if body_lines:
        body_lines = body_lines[:random.randint(1, len(body_lines))]
    pitch = t.fs + t.px(6)
    body_h = len(body_lines) * pitch
    has_img = w >= t.px(260) and random.random() < .55
    img_h = t.px(random.randint(120, 200)) if has_img else 0
    bar_h = t.fs_sm + t.px(16)
    inner_h = (pad + head_h + t.px(8) + body_h
               + (t.px(10) + img_h if has_img else 0)
               + t.px(10) + bar_h + pad)
    rect = (x, y, x + w, y + inner_h)
    pid, sur = _panel_paint(d, t, gt, rect, None, surround)
    yy = y + pad
    # header: avatar + name + muted timestamp
    w_avatar(d, t, gt, pid, x + pad, yy, av, initial=sender[0])
    nx = x + pad + av + t.px(10)
    b = w_label(d, t, gt, pid, nx, yy, w - 2 * pad - av - t.px(10),
                txt=sender, role="bold")
    ty = (b[3] + t.px(2)) if b else yy + t.fs + t.px(2)
    w_label(d, t, gt, pid, nx, ty, w - 2 * pad - av - t.px(10),
            txt=_relative_time(t), role="small", color=t.muted)
    yy += head_h + t.px(8)
    # body paragraph: each line is its own label + ink (blob-separation gap)
    for ln in body_lines:
        b = w_label(d, t, gt, pid, x + pad, yy, body_w, txt=ln, color=t.text)
        if b is None:
            break
        yy = b[3] + t.px(6)
    if has_img:
        yy = max(yy, y + pad + head_h + t.px(8)) + t.px(4)
        w_image(d, t, gt, pid, x + pad, yy, body_w, img_h, surround=sur)
        yy += img_h + t.px(10)
    # action bar: like / comment / share icon-buttons + small count labels
    by = rect[3] - pad - bar_h
    ax = x + pad
    s = t.fs_sm + t.px(4)
    for kind in ("bell", "dots", "arrow_r"):
        if ax + s + t.px(40) > x + w - pad:
            break
        col = t.accent if random.random() < .3 else t.muted
        w_icon(d, t, gt, pid, ax, by + (bar_h - s) // 2, s,
               kind=kind, color=col)
        cx = ax + s + t.px(5)
        cb = w_label(d, t, gt, pid, cx, by + (bar_h - t.fs_sm) // 2,
                     t.px(48), txt=num_token(t), role="small", color=t.muted)
        ax = (cb[2] if cb else cx + t.px(24)) + t.px(18)
    return rect[3]


def compose_social(d, t, gt, W, H, y0=0):
    """Social media feed: top navbar (with search), a horizontal stories row
    of circular avatars, a centered single column of post cards (avatar +
    name + timestamp header, body paragraph, optional image, icon-button
    action bar), and an optional right column of suggested-people cards."""
    ytop = navbar(d, t, gt, W, y0) if random.random() < .85 else y0
    m = t.gap + 2
    # optional right column of "suggested people" cards
    right_w = 0
    if W >= t.px(980) and random.random() < .55:
        right_w = t.px(random.choice([240, 280]))
    avail = W - right_w - (m if right_w else 0)
    col_w = min(t.px(700), avail - 2 * m)
    if col_w < t.px(300):
        col_w = max(t.px(300), avail - 2 * m)
    cx0 = m + max(0, (avail - 2 * m - col_w)) // 2
    y = ytop + m
    cast = t.world["people"]
    # stories row: circular avatars above the feed
    if random.random() < .8 and y + t.px(64) < H - m:
        sid, ssur = _panel_paint(d, t, gt,
                                 (cx0, y, cx0 + col_w, y + t.px(64)),
                                 None, t.bg)
        sx = cx0 + t.px(12)
        sav = t.px(40)
        while sx + sav < cx0 + col_w - t.px(12):
            who = random.choice(cast)
            w_avatar(d, t, gt, sid, sx, y + t.px(10), sav, initial=who[0])
            w_label(d, t, gt, sid, sx - t.px(6),
                    y + t.px(12) + sav + t.px(2), sav + t.px(12),
                    txt=who.split()[0], role="small", color=t.muted)
            sx += sav + t.px(18)
        y += t.px(64) + m
    # centered single column of post cards
    guard = 0
    while y + t.px(120) < H - m and guard < 12:
        guard += 1
        sender = random.choice(cast)
        y = _social_post(d, t, gt, cx0, y, col_w, sender, surround=t.bg) + m
    # right column: suggested-people cards
    if right_w:
        rx = W - right_w
        ry = ytop + m
        if random.random() < .9 and ry + t.px(200) < H - m:
            ph = min(H - m - ry, t.px(random.randint(180, 300)))
            pid, sur = _panel_paint(d, t, gt,
                                    (rx, ry, rx + right_w - m, ry + ph),
                                    None, t.bg)
            pad = max(t.px(10), t.pad)
            py = ry + pad
            b = w_label(d, t, gt, pid, rx + pad, py, right_w - m - 2 * pad,
                        txt=phrase(t, "heading", random.randint(1, 2)),
                        role="bold")
            py = (b[3] + t.gap) if b else py + t.fs + t.px(6)
            av = t.px(30)
            row_h = av + t.px(10)
            while py + row_h < ry + ph - pad:
                who = random.choice(cast)
                w_avatar(d, t, gt, pid, rx + pad, py, av, initial=who[0])
                w_label(d, t, gt, pid, rx + pad + av + t.px(8),
                        py + t.px(2), right_w - m - 2 * pad - av - t.px(8)
                        - t.px(70), txt=who, role="small")
                bw = t.px(64)
                if rx + right_w - m - pad - bw > rx + pad + av + t.px(8):
                    w_button(d, t, gt, pid,
                             rx + right_w - m - pad - bw,
                             py + (av - (t.fs + t.px(16))) // 2,
                             style="secondary", txt=words(t, 1),
                             maxw=bw, surround=sur)
                py += row_h


def _notebook_sidebar(d, t, gt, y0, H, W):
    """Note-taking app folder/notebook sidebar: a left pane (panel
    border=True via its guarded edge against the page bg) of indented
    notebook/section rows. Each row is a 'button' hit target (border=False
    - undelimited rows, like list/tree rows elsewhere); the active row gets
    an accent fill (a drawn boundary, so it alone registers border=True).
    Expand chevrons + folder glyphs are icons; the row text is a label.
    Returns the sidebar width."""
    w = t.px(random.choice([200, 224, 248]))
    d.rectangle((0, y0, w - 1, H - 1), fill=t.surface)
    div = t.border  # vertical edge guarded against the page bg
    if not (visible(t.surface, t.bg) or visible(div, t.bg)):
        div = t.muted
    d.line([(w - 1, y0), (w - 1, H - 1)], fill=div)
    sid = gt.add("panel", (0, y0, w, H), None, True)
    y = y0 + t.pad
    # section header (e.g. "Notebooks"): pure ink label, no box of its own
    b = w_label(d, t, gt, sid, t.px(12), y, w - t.px(24),
                txt=phrase(t, "heading", random.randint(1, 2)), role="small",
                color=t.muted)
    y = (b[3] + t.px(8)) if b else y + t.px(18)
    n = random.randint(6, 12)
    active = random.randrange(n)
    pitch = t.px(28)
    depth = 0
    af = mix(t.accent, t.surface, .18)
    if not visible(af, t.surface):
        af = mix(t.accent, t.surface, .38)
    for i in range(n):
        if y + pitch > H - t.px(4):
            break
        depth = max(0, min(2, depth + random.choice([-1, 0, 0, 0, 1, 1])))
        ix = t.px(10) + depth * t.px(16)
        row = (t.px(4), y, w - t.px(4), y + pitch)
        if i == active:
            rrect(d, t, row, fill=af, radius=min(t.radius, t.px(6)))
            rid = gt.add("button", row, sid, True)
        else:
            rid = gt.add("button", row, sid, False)
        s = t.px(13)
        col = t.accent if i == active else t.muted
        # leading expand-chevron OR a notebook/folder glyph icon
        w_icon(d, t, gt, rid, ix, y + (pitch - s) // 2, s,
               kind="chevron_d" if depth == 0 and random.random() < .4
               else None, color=col)
        lx = ix + s + t.px(6)
        w_label(d, t, gt, rid, lx, y + (pitch - t.fs_sm) // 2,
                w - lx - t.px(28),
                txt=phrase(t, "nav", random.randint(1, 2)), role="small",
                color=t.text if i == active else t.muted)
        # occasional note-count badge at the row's trailing edge
        if random.random() < .3 and w - t.px(34) > lx + t.px(40):
            w_label(d, t, gt, rid, w - t.px(30),
                    y + (pitch - t.fs_sm) // 2, t.px(24),
                    txt=str(random.randint(1, 99)), role="small",
                    color=t.muted)
        y += pitch
    return w


# formatting-toolbar glyphs an editor exposes (text style / list / insert /
# more...) - each cell is just an icon button; reuse the hand-drawn kinds
_FMT_ICONS = ["menu", "grid", "plus", "dots", "arrow_r", "search"]


def _fmt_toolbar(d, t, gt, par, x, y, w, surround):
    """Compact rich-text formatting toolbar inside the editor pane: a row of
    small icon buttons. Modern themes draw ghost buttons (border=False, glyph
    ink - undelimited hit targets); legacy themes draw raised-bevel squares
    (border=True). Group separators are free-standing hairlines with NO GT.
    Returns the bottom y."""
    s = t.px(random.randint(20, 26))
    legacy = t.era == "legacy"
    cx = x
    xlim = x + w
    groups = random.randint(2, 4)
    for g in range(groups):
        if g > 0:  # group separator: lone hairline, NO element, NO ink
            cx += t.px(5)
            sep_col = mix(t.border, surround, .4)
            if visible(sep_col, surround):
                d.line([(cx, y + t.px(3)), (cx, y + s - t.px(3))],
                       fill=sep_col)
            cx += t.px(7)
        for _ in range(random.randint(2, 4)):
            if cx + s > xlim:
                break
            box = (cx, y, cx + s, y + s)
            if legacy:
                bevel_rect(d, t, box, raised=True, surround=surround,
                           face=surround)
                gt.add("button", box, par, True)
                icol = t.text
            else:
                gt.add("button", box, par, False)
                icol = t.accent if random.random() < .25 else t.muted
            gs = max(8, s - t.px(8))
            gx, gy = cx + (s - gs) // 2, y + (s - gs) // 2
            kind = random.choice(_FMT_ICONS)
            _icon_glyph(d, t, gx, gy, gs, icol, kind=kind)
            gt.ink((gx, gy, gx + gs, gy + gs))
            cx += s + t.px(4)
        if cx + s > xlim:
            break
    return y + s


def compose_notesapp(d, t, gt, W, H, y0=0):
    """Note-taking app (Notion / Evernote): three panes. Left a notebook/
    folder sidebar (indented label/button rows), middle a note list
    (list_card: title + preview + date), right the editor - a large heading,
    a formatting toolbar of icon buttons, then wrapped paragraph lines.
    Surround colors are threaded between panes (page bg -> sidebar surface;
    list/editor panels paint on the page bg)."""
    y = y0
    if random.random() < (.5 if t.era == "legacy" else .25):
        y = w_menubar(d, t, gt, W, y)
        if random.random() < .5:
            y = w_toolbar(d, t, gt, W, y)
    elif random.random() < .6:
        y = navbar(d, t, gt, W, y)
    # left pane: notebook/folder sidebar (only when there's room for 3 panes)
    xl = (_notebook_sidebar(d, t, gt, y, H, W)
          if W >= t.px(900) and random.random() < .85 else 0)
    m = t.gap + 2
    # middle pane: the note list
    lw = min(t.px(random.randint(280, 360)), int((W - xl) * .42))
    if W - xl - lw - 2 * m - t.gap < t.px(260):  # no room for an editor pane
        list_card(d, t, gt, (xl + m, y + m, W - m, H - m))
        return
    list_card(d, t, gt, (xl + m, y + m, xl + m + lw, H - m))
    # right pane: the editor
    rx = xl + m + lw + t.gap
    pid, sur = _panel_paint(d, t, gt, (rx, y + m, W - m, H - m), None, t.bg)
    pad = t.pad
    px_ = rx + pad
    pw_ = W - m - pad - px_
    if pw_ < t.px(160):
        return
    ry = y + m + pad
    # large note title heading
    b = w_label(d, t, gt, pid, px_, ry, pw_,
                txt=phrase(t, "heading", random.randint(2, 5)),
                role="heading")
    ry = (b[3] + t.px(10)) if b else ry + t.px(24)
    # a small meta row (author avatar + edited time) on some notes
    if random.random() < .5 and ry + t.px(30) < H - m - pad:
        s = t.px(22)
        person = random.choice(t.world["people"])
        w_avatar(d, t, gt, pid, px_, ry, s, initial=person[0])
        w_label(d, t, gt, pid, px_ + s + t.px(8), ry + t.px(2),
                pw_ - s - t.px(16),
                txt=f"{person} · {num_token(t)}", role="small",
                color=t.muted)
        ry += s + t.px(10)
    # formatting toolbar of icon buttons
    if ry + t.px(30) < H - m - pad:
        ry = _fmt_toolbar(d, t, gt, pid, px_, ry, pw_, sur) + t.px(10)
    if random.random() < .55 and ry < H - m - pad - t.px(20):
        # thin rule under the toolbar: free-standing, NO GT
        rc = mix(t.border, sur, .55)
        if visible(rc, sur):
            d.line([(px_, ry), (W - m - pad - 1, ry)], fill=rc)
        ry += t.px(10)
    # note body: wrapped paragraph lines (each line its own label + ink)
    y_lim = H - m - pad - t.px(20)
    for _ in range(random.randint(2, 4)):
        col = t.text if random.random() < .75 else t.muted
        wrapw = int(pw_ * random.uniform(.85, 1.0))
        done = False
        for ln in paragraph_lines(t, t.font, wrapw):
            if ry + t.fs + t.px(6) > y_lim:
                done = True
                break
            b = w_label(d, t, gt, pid, px_, ry, wrapw, txt=ln, color=col)
            if b is None:
                done = True
                break
            ry = b[3] + t.px(6)  # >= px(6) gap keeps stacked lines separate
        if done:
            break
        ry += t.px(8)  # paragraph break


def compose_codereview(d, t, gt, W, H, y0=0):
    """Code review / unified-diff view: top action bar (change title +
    Approve/Merge), a changed-files tree sidebar, and a unified diff in the
    main pane. The diff has a line-number gutter (small labels) and monospace
    code token runs as pure ink (labels, never bordered - like the editor).
    Added/removed lines sit on a faint green/red row fill drawn as a panel,
    registered border=True ONLY where the tint reads against the surround
    (guarded with visible()); otherwise border=False. Each tinted row sits on
    plain pane surface on every side (a >=1px gutter gap separates adjacent
    rows), so a registered fill always has a genuinely drawn perimeter and the
    diff never fabricates internal shared edges."""
    # --- top action bar: change title + Approve / Merge -------------------
    bar_h = t.px(random.choice([44, 52, 60]))
    by1 = y0 + bar_h
    fill, div = _chrome_fill(t)
    d.rectangle((0, y0, W - 1, by1 - 1), fill=fill)
    d.line([(0, by1 - 1), (W - 1, by1 - 1)], fill=div)
    bid = gt.add("navbar", (0, y0, W, by1), None, True)
    tcol = t.text if visible(t.text, fill) else t.muted
    # right-aligned action buttons (fit-guarded), then the title fills the
    # remaining width on the left
    bx = W - t.px(16)
    for txt, style in (("Merge", "primary"), ("Approve", "secondary")):
        bw_ = int(t.font_for(txt, "button").getlength(txt)) + 2 * t.px(16)
        if bx - bw_ < t.px(180):
            break
        bb = w_button(d, t, gt, bid, bx - bw_,
                      y0 + (bar_h - (t.fs + t.px(18))) // 2,
                      style=style, txt=txt, maxw=bw_, surround=fill)
        bx = bb[0] - t.px(10)
    title_w = bx - t.px(16) - t.px(8)
    if title_w > t.px(60):
        w_label(d, t, gt, bid, t.px(16), y0 + (bar_h - t.fs_h) // 2, title_w,
                txt=phrase(t, "heading", random.randint(2, 4)),
                role="heading", color=tcol)

    # --- changed-files sidebar (reused IDE-style tree) --------------------
    xl = (_file_tree(d, t, gt, by1, H, W)
          if W >= t.px(720) and random.random() < .85 else 0)

    # --- unified diff pane ------------------------------------------------
    m = t.gap + 2
    px0 = xl + m if xl else m
    py0_, px1, py1 = by1, W, H
    pane_sur = t.bg
    pid = None
    # paint a pane surface where it reads against the page bg; the diff sits
    # on it. Where surface is flush with bg, keep the bg and skip the panel
    # (no invisible boundary registered).
    if visible(t.field, t.bg) and random.random() < .5:
        d.rectangle((px0, py0_, px1 - 1, py1 - 1), fill=t.field)
        pid = gt.add("panel", (px0, py0_, px1, py1), None, True)
        pane_sur = t.field
    elif visible(t.surface, t.bg):
        d.rectangle((px0, py0_, px1 - 1, py1 - 1), fill=t.surface)
        pid = gt.add("panel", (px0, py0_, px1, py1), None, True)
        pane_sur = t.surface

    fam = random.choice(MONO_POOL) if MONO_POOL else t.family
    fmono = load_font(t.fs_sm, False, fam)
    gut = t.px(46)
    pad = t.px(10)
    pitch = t.fs + t.px(8)            # row pitch
    rowh = pitch - t.px(2)            # tinted-row height (leaves a gutter gap)
    cx0 = px0 + gut
    code_x1 = px1 - pad
    # diff token palette: monospace syntax colors, all readable on the pane
    pal = [c for c in (t.text, t.muted, t.accent, t.accent2,
                       mix(t.accent, t.text, .5)) if visible(c, pane_sur)]
    pal = pal or [t.text]
    # faint green (add) / red (remove) row tints, mixed toward the pane so
    # they stay subtle the way real diffs are; bump the mix if the faint one
    # is not visibly distinct.
    add_tint = mix(hsl(135, .55, .50), pane_sur, .18)
    if not visible(add_tint, pane_sur):
        add_tint = mix(hsl(135, .60, .50), pane_sur, .34)
    del_tint = mix(hsl(8, .65, .52), pane_sur, .18)
    if not visible(del_tint, pane_sur):
        del_tint = mix(hsl(8, .70, .52), pane_sur, .34)
    sign_col = {"+": hsl(135, .55, .62 if t.dark else .40),
                "-": hsl(8, .60, .64 if t.dark else .45)}

    y = py0_ + pad
    nlines = max(0, min((py1 - pad - y) // pitch, 34))
    lineno = random.randint(1, 90)
    comment_at = (random.randrange(nlines)
                  if nlines >= 6 and random.random() < .5 else -1)
    for i in range(nlines):
        if y + rowh > py1 - pad:  # no room for another full row in the pane
            break
        if i == comment_at:
            # inline review comment panel spanning the code column
            ch = min(pitch * random.randint(2, 3), py1 - pad - y)
            if ch < t.px(24):
                continue
            crect = (cx0 - t.px(4), y, code_x1, y + ch)
            cpid, csur = _panel_paint(d, t, gt, crect, pid, pane_sur)
            ipad = t.px(6)
            s = t.px(18)
            w_avatar(d, t, gt, cpid, crect[0] + ipad, y + ipad, s,
                     initial=random.choice(t.world["people"])[0])
            w_label(d, t, gt, cpid, crect[0] + ipad + s + t.px(6),
                    y + ipad + t.px(1),
                    code_x1 - crect[0] - ipad - s - t.px(12),
                    txt=phrase(t, "body", random.randint(2, 4), cap=False),
                    role="small", color=t.muted)
            y += ch + t.px(2)
            continue
        # diff sign decides the row tint (context / add / removed)
        r = random.random()
        sign = "+" if r < .28 else "-" if r < .46 else " "
        ry = y
        row_sur = pane_sur
        if sign != " ":
            tint = add_tint if sign == "+" else del_tint
            if visible(tint, pane_sur):
                rrow = (px0, ry, px1, ry + rowh)
                d.rectangle((rrow[0], rrow[1], rrow[2] - 1, rrow[3] - 1),
                            fill=tint)
                gt.add("panel", rrow, pid, True)
                row_sur = tint
            # if the tint is indistinguishable from the pane, draw nothing and
            # register nothing for the fill (no fabricated boundary) - the row
            # is still recognizably a diff line via its +/- sign ink.
            sx = px0 + t.px(6)
            sty = ry + (rowh - t.fs_sm) // 2 - 1
            sc = sign_col[sign] if visible(sign_col[sign], row_sur) else (
                t.text if visible(t.text, row_sur) else t.muted)
            d.text((sx, sty), sign, font=fmono, fill=sc)
            sb = d.textbbox((sx, sty), sign, font=fmono)
            if sb[2] > sb[0] and sb[3] > sb[1]:
                gt.add("label", sb, pid, False, meta={"text": sign})
                gt.ink(sb)
        # line number (small label in the gutter)
        num = str(lineno)
        lineno += 0 if sign == "-" else 1
        nty = ry + (rowh - t.fs_sm) // 2 - 1
        nbx = px0 + gut - t.px(8) - fmono.getlength(num)
        ncol = mix(t.muted, row_sur, .65)
        if not visible(ncol, row_sur):
            ncol = t.muted if visible(t.muted, row_sur) else t.text
        d.text((nbx, nty), num, font=fmono, fill=ncol)
        nb = d.textbbox((nbx, nty), num, font=fmono)
        if nb[2] > nb[0] and nb[3] > nb[1]:
            gt.add("label", nb, pid, False, meta={"text": num})
            gt.ink(nb)
        # monospace code token runs (pure ink, never bordered)
        indent = random.choice([0, 0, 1, 1, 2, 3])
        cx = cx0 + indent * int(fmono.getlength("  "))
        for _ in range(random.randint(1, 4)):
            s0 = fit_text(fmono, phrase(t, "code", random.randint(1, 2),
                                        cap=False), code_x1 - cx)
            if not s0:
                break
            col = random.choice(pal)
            if not visible(col, row_sur):
                col = next((c for c in (t.text, t.muted)
                            if visible(c, row_sur)), t.text)
            d.text((cx, nty), s0, font=fmono, fill=col)
            bb = d.textbbox((cx, nty), s0, font=fmono)
            if bb[2] > bb[0] and bb[3] > bb[1]:
                gt.add("label", bb, pid, False, meta={"text": s0})
                gt.ink(bb)
            cx = bb[2] + int(fmono.getlength(" "))
            if cx > code_x1 - t.px(20):
                break
        y += pitch


def _db_tree(d, t, gt, x0, y0, w, H):
    """DB-admin sidebar: a tree of databases (chevron rows) each expanding to
    indented table rows (grid-icon rows). Same honest-supervision pattern as
    ``_file_tree`` - the sidebar panel boundary is a guarded divider; every
    row registers 'button' (a hit target), expand chevrons / table icons are
    owned ink. Returns the sidebar width consumed."""
    d.rectangle((x0, y0, x0 + w - 1, H - 1), fill=t.surface)
    div = t.border
    if not (visible(t.surface, t.bg) or visible(div, t.bg)):
        div = t.muted  # boundary of a border=True panel must be drawn
    d.line([(x0 + w - 1, y0), (x0 + w - 1, H - 1)], fill=div)
    sid = gt.add("panel", (x0, y0, x0 + w, H), None, True)
    y = y0 + t.pad
    pitch = t.px(26)
    rows = []  # (depth, is_db)
    for _ in range(random.randint(2, 4)):
        rows.append((0, True))
        if random.random() < .75:
            for _ in range(random.randint(2, 6)):
                rows.append((1, False))
    active = random.randrange(len(rows))
    for i, (depth, is_db) in enumerate(rows):
        if y + pitch > H - t.px(4):
            break
        row = (x0 + t.px(4), y, x0 + w - t.px(4), y + pitch)
        if i == active:
            rrect(d, t, row, fill=mix(t.accent, t.surface, .18),
                  radius=min(t.radius, t.px(4)))
            gt.add("button", row, sid, True)
        else:
            gt.add("button", row, sid, False)
        ix = x0 + t.px(10) + depth * t.px(16)
        s = t.px(13)
        gy = y + (pitch - s) // 2
        col = t.text if i == active else t.muted
        if is_db:
            w_icon(d, t, gt, sid, ix, gy, s, kind="chevron_d", color=col)
        else:
            w_icon(d, t, gt, sid, ix, gy, s, kind="grid", color=col)
        tx = ix + s + t.px(6)
        w_label(d, t, gt, sid, tx, y + (pitch - t.fs_sm) // 2,
                x0 + w - tx - t.px(10),
                txt=phrase(t, "file", 1, cap=False), role="small",
                color=t.text if (is_db or i == active) else t.muted)
        y += pitch
    return w


def compose_dbconsole(d, t, gt, W, H, y0=0):
    """Database admin console: a databases/tables sidebar tree on the left, a
    toolbar + tab strip on top, a bordered SQL query editor (line-number
    gutter + syntax-colored monospace token runs, the compose_editor token
    approach) in the upper main pane, a results grid (w_table: header + zebra
    rows) in the lower main pane, and a bottom status bar."""
    if random.random() < (.7 if t.era == "legacy" else .4):
        y0 = w_menubar(d, t, gt, W, y0)
    y0 = w_toolbar(d, t, gt, W, y0)
    ytop = tabs(d, t, gt, W, y0)
    hbot = w_statusbar(d, t, gt, W, H) if random.random() < .9 else 0
    Hb = H - hbot

    sw = (_db_tree(d, t, gt, 0, ytop, t.px(random.choice([208, 232, 256])),
                   Hb) if W >= t.px(760) else 0)

    m = t.gap + 2
    mx0, mx1 = sw + m, W - m
    my0, my1 = ytop + m, Hb - m
    if mx1 - mx0 < t.px(280) or my1 - my0 < t.px(200):
        w_table(d, t, gt, (mx0, my0, mx1, my1))
        return

    # --- upper pane: SQL query editor (bordered panel, gutter + tokens) ---
    qh = (my1 - my0) // 2
    qrect = (mx0, my0, mx1, my0 + qh)
    fam = random.choice(MONO_POOL) if MONO_POOL else t.family
    fmono = load_font(t.fs_sm, False, fam)
    qx0, qy0, qx1, qy1 = qrect
    pane_sur = t.bg
    if visible(t.field, t.bg):
        d.rectangle((qx0, qy0, qx1 - 1, qy1 - 1), fill=t.field)
        pid = gt.add("panel", qrect, None, True)
        pane_sur = t.field
    elif visible(t.surface, t.bg):
        d.rectangle((qx0, qy0, qx1 - 1, qy1 - 1), fill=t.surface)
        pid = gt.add("panel", qrect, None, True)
        pane_sur = t.surface
    else:  # guarantee a drawn boundary for the editor panel
        oc = next((c for c in (t.border, t.muted, t.text)
                   if visible(c, t.bg)), t.text)
        d.rectangle((qx0, qy0, qx1 - 1, qy1 - 1), outline=oc,
                    width=max(1, t.bw))
        pid = gt.add("panel", qrect, None, True)
    gut = t.px(36)
    # gutter divider rule: owned-by-nothing hard negative (no GT)
    grule = (t.border if visible(t.border, pane_sur)
             else mix(t.muted, pane_sur, .5))
    d.line([(qx0 + gut, qy0 + t.px(4)), (qx0 + gut, qy1 - t.px(4))],
           fill=grule)
    pitch = t.fs_sm + t.px(6)
    pad = t.px(8)
    nlines = max(0, min((qy1 - qy0 - 2 * pad) // pitch, 16))
    pal = [t.text, t.muted, t.accent, t.accent2, mix(t.accent, t.text, .5)]
    y = qy0 + pad
    for i in range(nlines):
        num = str(i + 1)
        nx = qx0 + gut - t.px(8) - fmono.getlength(num)
        d.text((nx, y), num, font=fmono, fill=mix(t.muted, pane_sur, .55))
        nb = d.textbbox((nx, y), num, font=fmono)
        gt.add("label", nb, pid, False, meta={"text": num})
        gt.ink(nb)
        cx = qx0 + gut + t.px(8) + (t.px(14) if random.random() < .35 else 0)
        for _ in range(random.randint(1, 4)):
            s0 = phrase(t, "code", random.randint(1, 2), cap=False)
            s0 = fit_text(fmono, s0, qx1 - t.px(8) - cx)
            if not s0:
                break
            d.text((cx, y), s0, font=fmono, fill=random.choice(pal))
            b = d.textbbox((cx, y), s0, font=fmono)
            if b[2] > b[0] and b[3] > b[1]:
                gt.add("label", b, pid, False, meta={"text": s0})
                gt.ink(b)
            cx = b[2] + t.px(8)
        y += pitch

    # --- lower pane: results grid (header + zebra rows of cell values) ---
    grid_top = my0 + qh + m
    if my1 - grid_top >= t.px(140):
        w_table(d, t, gt, (mx0, grid_top, mx1, my1), ctx="cell")


_PRIORITIES = {"latin": ("Low", "Normal", "High", "Urgent"),
               "cyrillic": ("Низкий", "Обычный", "Высокий", "Срочный"),
               "greek": ("Χαμηλή", "Κανονική", "Υψηλή", "Επείγουσα")}
_STATUSES = {"latin": ("Open", "Pending", "On hold", "Solved", "Closed"),
             "cyrillic": ("Открыта", "В ожидании", "Решена", "Закрыта"),
             "greek": ("Ανοιχτό", "Σε εκκρεμότητα", "Επιλύθηκε", "Κλειστό")}


def compose_helpdesk(d, t, gt, W, H, y0=0):
    """Help desk / issue tracker: a saved-views filter sidebar, a middle
    ticket list (list_card rows), and a right-hand ticket detail pane with a
    subject heading, a meta row (avatar + requester + status dropdown +
    priority badge), a conversation thread (bubbles or paragraph body) and a
    reply input pinned to the bottom."""
    ytop = navbar(d, t, gt, W, y0) if random.random() < .75 else y0
    # filter / saved-views sidebar on the left (room permitting)
    xl = (sidebar(d, t, gt, ytop, H, W, "left")
          if W >= t.px(940) and random.random() < .8 else 0)
    m = t.gap + 2
    # ticket list column
    lw = min(t.px(random.randint(280, 360)), int((W - xl) * .42))
    detail_room = W - xl - lw - 2 * m - t.gap
    if detail_room < t.px(260):  # no room for a detail pane: list fills it
        list_card(d, t, gt, (xl + m, ytop + m, W - m, H - m))
        return
    list_card(d, t, gt, (xl + m, ytop + m, xl + m + lw, H - m))

    # ---- right-hand ticket detail pane ----
    rx = xl + m + lw + t.gap
    pid, sur = _panel_paint(d, t, gt, (rx, ytop + m, W - m, H - m), None, t.bg)
    px_ = rx + t.pad
    pw_ = W - m - t.pad - px_
    ry = ytop + m + t.pad

    # subject heading
    b = w_label(d, t, gt, pid, px_, ry, pw_,
                txt=phrase(t, "heading", random.randint(2, 5)),
                role="heading")
    ry = (b[3] + t.px(10)) if b else ry + t.px(22)

    # meta row: avatar + requester, then status dropdown + priority badge
    requester = random.choice(t.world["people"])
    s = t.px(26)
    w_avatar(d, t, gt, pid, px_, ry, s, initial=requester[0])
    # right cluster (status dropdown + priority badge) is laid out first so
    # the requester label can be fit-guarded to the remaining width
    locale = t.locale if t.locale in _STATUSES else "latin"
    bw_pri = 0
    if random.random() < .7:
        prio = random.choice(_PRIORITIES[locale])
        bb = w_badge(d, t, gt, pid, px_, ry + (s - t.fs_sm - t.px(8)) // 2,
                     maxw=pw_, txt=prio, surround=sur)
        bw_pri = (bb[2] - bb[0] + t.px(8)) if bb else 0
    dw = min(t.px(random.randint(120, 168)), pw_ - bw_pri - t.px(120))
    statx = px_ + pw_ - bw_pri - dw
    rlim = px_ + pw_
    if dw >= t.px(90) and statx > px_ + s + t.px(60):
        status = random.choice(_STATUSES[locale])
        w_input(d, t, gt, pid, statx, ry + (s - t.fs - t.px(18)) // 2, dw,
                dropdown=True, surround=sur, state="filled", txt=status)
        if bw_pri:  # priority badge flush-right of the status dropdown
            prio = random.choice(_PRIORITIES[locale])
            w_badge(d, t, gt, pid, statx + dw + t.px(8),
                    ry + (s - t.fs_sm - t.px(8)) // 2, maxw=bw_pri,
                    txt=prio, surround=sur)
        rlim = statx - t.px(10)
    w_label(d, t, gt, pid, px_ + s + t.px(8), ry + t.px(3),
            max(t.px(40), rlim - (px_ + s + t.px(8))),
            txt=requester, role="small")
    ry += s + t.px(12)

    # divider under the meta row: free-standing rule, NO GT (hard negative)
    if random.random() < .6 and visible(t.border, sur):
        d.line([(px_, ry), (px_ + pw_ - 1, ry)], fill=mix(t.border, sur, .7))
        ry += t.px(10)

    # reply input pinned to the bottom of the pane
    reply_h = t.fs + t.px(18)
    reply_top = H - m - t.pad - reply_h
    if reply_top - t.px(8) > ry + t.px(40):
        w_input(d, t, gt, pid, px_, reply_top, pw_, surround=sur,
                state=random.choice(["placeholder", "empty"]))

    # conversation thread above the reply box
    conv_lim = reply_top - t.px(12)
    if random.random() < .5:  # chat-style bubbles
        while ry < conv_lim - t.px(60):
            outgoing = random.random() < .45
            if not outgoing and random.random() < .7:
                w_avatar(d, t, gt, pid, px_, ry, t.px(24),
                         initial=requester[0])
            ny = w_msg_bubble(d, t, gt, pid, px_ + t.px(34),
                              px_ + pw_, ry, outgoing, sur)
            if ny <= ry:
                break
            ry = ny
    else:  # paragraph conversation body (pure ink)
        for _ in range(random.randint(1, 3)):
            wrapw = int(pw_ * random.uniform(.85, 1.0))
            done = False
            for ln in paragraph_lines(t, t.font, wrapw):
                if ry + t.fs + t.px(6) > conv_lim:
                    done = True
                    break
                b = w_label(d, t, gt, pid, px_, ry, wrapw, txt=ln,
                            color=t.text if random.random() < .75 else t.muted)
                if b is None:
                    done = True
                    break
                ry = b[3] + t.px(6)
            if done:
                break
            ry += t.px(8)


def _slide_panel(d, t, gt, rect, parent, surround):
    """Paint a slide-surface panel with a GENUINELY DRAWN boundary against
    its actual ``surround`` (fill if the fill contrasts, else an outline, else
    a legacy bevel). Returns (panel_id, inner_surround) or (None, surround)
    when nothing visible can be painted - caller then registers nothing."""
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None, surround
    if t.era == "legacy":
        d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=t.surface)
        bevel_rect(d, t, rect, raised=True, surround=surround, face=t.surface)
        return gt.add("panel", rect, parent, True), t.surface
    # prefer a filled slide surface; fall back to an outline; both visibility-
    # guarded against the real surround so border=True is always honest
    fill = t.surface if visible(t.surface, surround) else (
        t.field if visible(t.field, surround) else None)
    if fill is not None:
        rrect(d, t, rect, fill=fill, radius=t.radius)
        return gt.add("panel", rect, parent, True), fill
    oc = next((c for c in (t.border, t.muted, t.text)
               if visible(c, surround)), None)
    if oc is not None:
        rrect(d, t, rect, outline=oc, width=max(1, t.panel_bw or t.bw),
              radius=t.radius)
        return gt.add("panel", rect, parent, True), surround
    return None, surround


def _slide_thumb(d, t, gt, rect, parent, surround, n):
    """One numbered slide thumbnail in the rail: a small bordered mini-slide
    with a thin title band and one or two placeholder shapes. The number sits
    OUTSIDE the thumbnail (its own label), like a real slide-sorter index."""
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    pid, sur = _slide_panel(d, t, gt, rect, parent, surround)
    if pid is None:
        return
    pad = max(t.px(4), t.px(6))
    ix0, iy0 = x0 + pad, y0 + pad
    iw = x1 - x0 - 2 * pad
    # thin title band (a borderless content placeholder bar, NOT a box side):
    # a filled accent/muted strip - ink, never a registered border
    bh = max(t.px(5), t.fs_sm // 2)
    bw_ = int(iw * random.uniform(.45, .8))
    if bw_ >= 4 and iy0 + bh <= y1 - pad:
        bc = mix(t.accent, sur, .55)
        if not visible(bc, sur):
            bc = mix(t.muted, sur, .6)
        d.rectangle((ix0, iy0, ix0 + bw_ - 1, iy0 + bh - 1), fill=bc)
        gt.ink((ix0, iy0, ix0 + bw_, iy0 + bh))
    # one or two placeholder shapes (filled blocks = content ink, no GT box)
    yy = iy0 + bh + max(t.px(3), t.px(4))
    sc = mix(t.muted, sur, .45)
    if not visible(sc, sur):
        sc = mix(t.text, sur, .5)
    nshapes = random.randint(1, 2)
    if nshapes == 1 and yy + t.px(8) <= y1 - pad:
        sh = y1 - pad - yy
        if iw >= 4 and sh >= 4:
            d.rectangle((ix0, yy, ix0 + iw - 1, yy + sh - 1), fill=sc)
            gt.ink((ix0, yy, ix0 + iw, yy + sh))
    elif nshapes == 2:
        gap = max(t.px(3), t.px(4))
        sw = (iw - gap) // 2
        sh = y1 - pad - yy
        if sw >= 4 and sh >= 4:
            for k in range(2):
                sx = ix0 + k * (sw + gap)
                d.rectangle((sx, yy, sx + sw - 1, yy + sh - 1), fill=sc)
                gt.ink((sx, yy, sx + sw, yy + sh))


def compose_slides(d, t, gt, W, H, y0=0):
    """Presentation editor (PowerPoint / Keynote): a top toolbar, a left rail
    of numbered slide thumbnails (mini layouts), the current slide canvas (a
    large bordered panel: title, bullet lines, a w_image placeholder), and an
    optional bottom notes strip. Every panel boundary is visibility-guarded."""
    y = y0
    if random.random() < (.7 if t.era == "legacy" else .35):
        y = w_menubar(d, t, gt, W, y)
    y = w_toolbar(d, t, gt, W, y)
    m = t.gap + 2
    # optional bottom notes strip
    hbot = 0
    notes_top = 0
    if random.random() < .45 and H - y > t.px(360):
        hbot = t.px(random.choice([72, 96, 120]))
        notes_top = H - hbot
    H_ = H - hbot
    # left rail of slide thumbnails
    rail_w = min(t.px(random.choice([150, 176, 200])), int((W - 2 * m) * .26))
    rx0, rx1 = m, m + rail_w
    rid, rsur = _slide_panel(d, t, gt, (rx0, y + m, rx1, H_ - m), None, t.bg)
    # thumbnails laid inside the rail (or directly on bg if the rail surface
    # was not visibly paintable - then thumbs guard against the page bg)
    inner_sur = rsur if rid is not None else t.bg
    tpad = t.px(10)
    tx0 = rx0 + tpad
    tw = rail_w - 2 * tpad
    ty = y + m + tpad
    # number gutter to the LEFT of each thumb (the slide index)
    numw = t.px(18)
    thumb_x0 = tx0 + numw + t.px(4)
    thumb_w = tw - numw - t.px(4)
    th = max(t.px(48), int(thumb_w * .60))
    n = 1
    while ty + th <= H_ - m - tpad and thumb_w >= t.px(40) and n <= 12:
        w_label(d, t, gt, rid, tx0, ty + (th - t.fs_sm) // 2, numw,
                txt=str(n), role="small", color=t.muted)
        _slide_thumb(d, t, gt, (thumb_x0, ty, thumb_x0 + thumb_w, ty + th),
                     rid, inner_sur, n)
        ty += th + t.px(10)
        n += 1
    # center: the current slide canvas
    cx0 = rx1 + t.gap
    cx1 = W - m
    cy0 = y + m
    cy1 = H_ - m
    if cx1 - cx0 < t.px(200) or cy1 - cy0 < t.px(160):
        # no room for a real canvas: just register the notes strip if any
        if notes_top:
            _slide_panel(d, t, gt, (m, notes_top + t.px(2), W - m, H - m),
                         None, t.bg)
        return
    # keep the canvas a presentation-style 4:3 / 16:9 frame, centered
    avail_w = cx1 - cx0
    avail_h = cy1 - cy0
    ar = random.choice([4 / 3, 16 / 9, 16 / 10])
    cw = avail_w
    chh = int(cw / ar)
    if chh > avail_h:
        chh = avail_h
        cw = int(chh * ar)
    cxs = cx0 + (avail_w - cw) // 2
    cys = cy0 + (avail_h - chh) // 2
    canvas = (cxs, cys, cxs + cw, cys + chh)
    pid, sur = _slide_panel(d, t, gt, canvas, None, t.bg)
    pad = max(t.pad, t.px(16))
    ix = cxs + pad
    iw = cw - 2 * pad
    iy = cys + pad
    if pid is not None and iw >= t.px(60):
        # slide title
        b = w_label(d, t, gt, pid, ix, iy, iw,
                    txt=phrase(t, "heading", random.randint(1, 4)),
                    role="display" if cw >= t.px(420) else "heading")
        iy = (b[3] + t.gap + t.px(4)) if b else iy + t.px(24)
        # bullet lines (text ink) on the left, optional image placeholder right
        body_x1 = cxs + cw - pad
        if random.random() < .65 and iw >= t.px(260):
            img_w = int(iw * random.uniform(.34, .46))
            img_h = min(chh - (iy - cys) - pad,
                        max(t.px(80), int(img_w * random.uniform(.6, .8))))
            if img_h >= t.px(60):
                ix_img = cxs + cw - pad - img_w
                w_image(d, t, gt, pid, ix_img, iy, img_w, img_h, surround=sur)
                body_x1 = ix_img - t.gap
        bw_text = body_x1 - ix
        by = iy
        for _ in range(random.randint(2, 5)):
            if by + t.fs + t.px(8) > cys + chh - pad or bw_text < t.px(60):
                break
            # bullet glyph: a small filled disc = content ink, no GT box
            bs = max(t.px(4), t.fs_sm // 3)
            byc = by + (t.fs - bs) // 2 + t.px(2)
            bcol = t.accent if visible(t.accent, sur) else mix(t.text, sur, .3)
            ellipse(d, t, (ix, byc, ix + bs, byc + bs), fill=bcol)
            gt.ink((ix, byc, ix + bs, byc + bs))
            tx = ix + bs + t.px(8)
            b = w_label(d, t, gt, pid, tx, by, body_x1 - tx,
                        txt=phrase(t, "body", random.randint(2, 6)),
                        color=t.text)
            by = (b[3] + t.px(8)) if b else by + t.fs + t.px(8)
    # bottom notes strip (its own bordered panel + a couple of borderless
    # note lines)
    if notes_top:
        npid, nsur = _slide_panel(d, t, gt, (m, notes_top + t.px(2), W - m,
                                             H - m), None, t.bg)
        if npid is not None:
            npad = max(t.px(8), t.pad // 2)
            nx = m + npad
            ny = notes_top + t.px(2) + npad
            nw = W - 2 * m - 2 * npad
            b = w_label(d, t, gt, npid, nx, ny, nw,
                        txt=phrase(t, "settings", random.randint(1, 2)),
                        role="small", color=t.muted)
            ny = (b[3] + t.px(5)) if b else ny + t.px(12)
            for ln in paragraph_lines(t, t.font_sm, nw,
                                      n_sentences=random.randint(1, 2)):
                if ny + t.fs_sm + t.px(4) > H - m - npad:
                    break
                b = w_label(d, t, gt, npid, nx, ny, nw, txt=ln, role="small")
                if b is None:
                    break
                ny = b[3] + t.px(6)


def compose_gantt(d, t, gt, W, H, y0=0):
    """Project timeline / Gantt chart: a date/month header band, a left
    task-list column (task names, optional assignee avatar) and a right
    timeline where each task row carries a short colored rounded bar spanning
    a few columns at an x-offset along the time axis.

    Surround threading follows the calendar pattern: the chart sheet paints
    t.surface only when it reads against the page bg, and that actual fill is
    the surround every child (bars, labels) is guarded against. Week
    gridlines and dependency connector lines are deliberate UNOWNED ink - 
    they get NO gt.add (invariant 3 / hard negatives, like chart gridlines).
    Each timeline bar registers as a 'panel' border=True ONLY where its fill
    is visible against the surround it lands on (invariant 1)."""
    ytop = navbar(d, t, gt, W, y0) if random.random() < .7 else y0
    m = t.gap + 2
    ty = ytop + m
    # title row
    b = w_label(d, t, gt, None, m, ty, int(W * .5),
                txt=phrase(t, "heading", random.randint(1, 3)),
                role="heading")
    ty = (b[3] + t.px(8)) if b else ty + t.fs_h + t.px(6)

    # chart sheet: surface when it reads against the page bg, else stay on bg
    sx0 = m
    sx1 = W - m
    sy0 = ty
    sy1 = H - m
    # left task-list column width (~28% of the chart, clamped)
    taskw = max(t.px(140), min(t.px(280), int((sx1 - sx0) * .28)))
    hh = t.fs_sm + t.px(12)                       # header band height
    rowh = t.px(random.choice([30, 34, 40]))      # task-row pitch
    ncols = random.choice([8, 10, 12, 14])        # time columns (days/weeks)
    timeline_x0 = sx0 + taskw
    colw = (sx1 - timeline_x0) / ncols
    nrows = int((sy1 - (sy0 + hh)) // rowh)
    if colw < t.px(22) or nrows < 4 or taskw < t.px(120):
        # too cramped for a readable timeline: fall back to a plain card
        card(d, t, gt, (m, ty, W - m, H - m))
        return
    nrows = min(nrows, random.randint(6, 12))
    gy1 = sy0 + hh + nrows * rowh

    sheet_fill = t.surface if visible(t.surface, t.bg) else None
    if sheet_fill:
        d.rectangle((sx0, sy0, sx1 - 1, gy1 - 1), fill=sheet_fill)
        pid = gt.add("panel", (sx0, sy0, sx1, gy1), None, True)
        csur = sheet_fill
    else:
        pid = None
        csur = t.bg

    # ---- date / month header band: month or week tick labels along the axis
    # (text found via the content mask - border=False ink, like all labels)
    hdr_col = t.muted if visible(t.muted, csur) else t.text
    label_every = max(1, ncols // random.choice([3, 4]))
    use_months = random.random() < .55
    mi = random.randrange(len(MONTHS))
    for c in range(0, ncols, label_every):
        lx = int(timeline_x0 + c * colw)
        lw = int(label_every * colw) - t.px(4)
        if lw < t.px(20):
            continue
        if use_months:
            txt = MONTHS[(mi + c // label_every) % len(MONTHS)][:3]
        else:
            txt = f"W{c // label_every + 1}"
        w_label(d, t, gt, pid, lx + t.px(4), sy0 + (hh - t.fs_sm) // 2,
                lw, txt=txt, role="small", color=hdr_col)
    # header / body separator hairline - UNOWNED ink (no gt.add)
    sep_col = t.border if visible(t.border, csur) else t.muted
    hdr_y = sy0 + hh
    d.line([(sx0, hdr_y), (sx1 - 1, hdr_y)], fill=sep_col)
    # task-column divider vline - UNOWNED ink (no gt.add)
    d.line([(timeline_x0, sy0), (timeline_x0, gy1 - 1)], fill=sep_col)

    # ---- vertical week gridlines across the timeline - UNOWNED ink
    grid_col = mix(sep_col, csur, .55)
    if not visible(grid_col, csur):
        grid_col = sep_col
    for c in range(1, ncols):
        gx = int(timeline_x0 + c * colw)
        d.line([(gx, hdr_y), (gx, gy1 - 1)], fill=grid_col)

    # ---- task rows: name (+ optional avatar) on the left, a bar on the right
    pad = t.px(8)
    world_people = t.world.get("people") or []
    bar_palette = [t.accent, t.accent2,
                   mix(t.accent, t.accent2, .5)]
    bar_spans = []   # (row, x0, x1, cy) kept for dependency connectors
    for r in range(nrows):
        ry = hdr_y + r * rowh
        # task name label (left column)
        name = (random.choice(world_people) if world_people
                and random.random() < .4
                else phrase(t, "heading", random.randint(1, 3)))
        ax = sx0 + pad
        avatar_w = 0
        if world_people and random.random() < .35:
            asz = min(t.px(22), rowh - t.px(8))
            if asz >= t.px(14):
                w_avatar(d, t, gt, pid, ax, ry + (rowh - asz) // 2, asz,
                         initial=random.choice(world_people)[:1])
                avatar_w = asz + t.px(6)
        lblw = taskw - 2 * pad - avatar_w
        if lblw >= t.px(24):
            w_label(d, t, gt, pid, ax + avatar_w,
                    ry + (rowh - t.fs) // 2, lblw, txt=name,
                    role="body", color=t.text if visible(t.text, csur)
                    else t.muted)

        # timeline bar: spans a few columns at an x-offset along the axis
        max_start = max(0, ncols - 2)
        c_start = random.randint(0, max_start)
        c_span = random.randint(2, max(2, min(ncols - c_start,
                                              random.choice([3, 4, 5, 6]))))
        bx0 = int(timeline_x0 + c_start * colw) + t.px(2)
        bx1 = int(timeline_x0 + (c_start + c_span) * colw) - t.px(2)
        bh = max(t.px(8), rowh - t.px(12))
        by0 = ry + (rowh - bh) // 2
        by1 = by0 + bh
        if bx1 - bx0 < t.px(10) or by1 - by0 < t.px(6):
            continue
        bar_fill = random.choice(bar_palette)
        # guard the fill against the surround; nudge toward accent if flush
        if not visible(bar_fill, csur):
            bar_fill = mix(t.accent, csur, .7)
        rad = 0 if t.era == "legacy" else min(t.px(5), bh // 2)
        box = (bx0, by0, bx1, by1)
        rrect(d, t, box, fill=bar_fill, radius=rad)
        # optional progress shading inside the bar (no own GT - interior ink)
        if random.random() < .45:
            frac = random.uniform(.25, .9)
            inx1 = bx0 + int((bx1 - bx0) * frac)
            prog = mix((0, 0, 0), bar_fill, .55) if not t.dark \
                else mix((255, 255, 255), bar_fill, .35)
            if inx1 - bx0 >= t.px(4) and visible(prog, bar_fill):
                rrect(d, t, (bx0, by0, inx1, by1), fill=prog, radius=rad)
        if visible(bar_fill, csur):
            gt.add("panel", box, pid, True)
            bar_spans.append((r, bx0, bx1, (by0 + by1) // 2))

    # ---- dependency connector lines between consecutive bars - UNOWNED ink
    dep_col = t.muted if visible(t.muted, csur) else sep_col
    for i in range(1, len(bar_spans)):
        r_a, ax0, ax1, ay = bar_spans[i - 1]
        r_b, bx0, bx1, by = bar_spans[i]
        if r_b - r_a != 1 or random.random() < .45:
            continue
        # elbow connector: out of the end of bar A, down, into the start of B
        midx = min(ax1 + t.px(8), bx0 - t.px(2))
        if midx <= ax1 or bx0 <= midx:
            continue
        d.line([(ax1, ay), (midx, ay)], fill=dep_col)
        d.line([(midx, ay), (midx, by)], fill=dep_col)
        d.line([(midx, by), (bx0, by)], fill=dep_col)


def _profile_tabs(d, t, gt, x0, x1, y, surround):
    """Profile tab strip (Posts / About / Photos): ghost-text tabs on the
    given surround; only the active tab draws its bottom accent indicator (a
    per-side border). The strip's own bottom hairline is the strip panel's
    bottom side when visible against the surround (otherwise no border).
    Returns the y below the strip."""
    h = t.px(36)
    if visible(t.border, surround):
        d.line([(x0, y + h - 1), (x1 - 1, y + h - 1)], fill=t.border)
        sid = gt.add("panel", (x0, y, x1, y + h), None, False,
                     (False, False, True, False))
    else:
        sid = gt.add("panel", (x0, y, x1, y + h), None, False)
    x = x0 + t.px(4)
    labels_ = ["Posts", "About", "Photos", "Likes", "Media", "Replies"]
    n = random.randint(3, 5)
    active = random.randrange(n)
    for i in range(n):
        s0 = (labels_[i] if i < len(labels_) and t.locale == "latin"
              else phrase(t, "nav", 1))
        font = t.font_for(s0, "button")
        tb_w = int(font.getlength(s0, direction=t.direction(s0))) + 2 * t.px(12)
        if x + tb_w > x1 - t.px(8):
            break
        tab = (x, y, x + tb_w, y + h)
        b = draw_text(d, t, x + t.px(12), y + (h - t.fs) / 2 - 1, s0,
                      "button", t.accent if i == active else t.muted)
        if b:
            gt.ink(b)
        if i == active:
            uw = max(2, t.px(2))
            d.rectangle((x, y + h - uw, x + tb_w - 1, y + h - 1), fill=t.accent)
            gt.add("button", tab, sid, False, (False, False, True, False),
                   meta={"text": s0})
        else:
            gt.add("button", tab, sid, False, meta={"text": s0})
        x += tb_w + t.px(6)
    return y + h


def _profile_feed(d, t, gt, x0, x1, y0, y1, surround):
    """Right-column content feed: a stack of post cards (heading + body
    lines + optional image), each a real card() on the given surround."""
    y = y0
    gap = t.gap
    n_max = random.randint(2, 4)
    for _ in range(n_max):
        room = y1 - y
        if room < t.px(110) or x1 - x0 < t.px(140):
            break
        ch = min(room, t.px(random.randint(120, 200)))
        card(d, t, gt, (x0, y, x1, y + ch), surround=surround)
        y += ch + gap


def compose_profilepage(d, t, gt, W, H, y0=0):
    """Account / user-profile page: wide banner image with a large circular
    avatar overlapping its lower edge, a name heading + muted handle, a row
    of action buttons (Follow / Message), a tab strip (Posts / About /
    Photos), then a two-column body: a left 'about' property grid and a
    right column of content cards. Everything sits on bg (surround = t.bg)
    so visibility guards thread the real page background."""
    ytop = navbar(d, t, gt, W, y0) if random.random() < .55 else y0
    m = t.gap + 2
    sur = t.bg

    # ---- banner image (handles its own border/visibility against bg) ----
    bx0, bx1 = m, W - m
    bw_ = bx1 - bx0
    bh = min(max(H - ytop - t.px(360), t.px(120)),
             t.px(random.randint(140, 210)))
    by0 = ytop + m
    by1 = by0 + bh
    have_banner = bw_ >= t.px(120) and bh >= t.px(80)
    if have_banner:
        w_image(d, t, gt, None, bx0, by0, bw_, bh, surround=sur)

    # ---- avatar overlapping the banner's lower edge ----
    av = t.px(random.choice([72, 84, 96]))
    left_align = random.random() < .7
    ax = (bx0 + t.px(20) if left_align
          else bx0 + (bw_ - av) // 2)
    # center the avatar on the banner's bottom edge (overlap); when there is
    # no banner, just sit it below ytop
    ay = (by1 - av // 2) if have_banner else (by0 + t.px(4))
    if ay + av > H - m:
        ay = H - m - av
    w_avatar(d, t, gt, None, ax, ay, av,
             initial=t.world["people"][0][0] if t.world["people"] else None)

    # ---- identity block: name heading + muted handle ----
    person = (t.world["people"][0] if t.world["people"]
              else words(t, random.randint(1, 2)))
    iy = ay + av + t.px(8)
    if left_align:
        ix = bx0 + t.px(20)
        name_w = min(int(bw_ * .55), bw_ - t.px(40))
    else:
        ix = bx0 + t.px(20)
        name_w = bw_ - t.px(40)
    nb = draw_text(d, t, ix, iy, person, "heading", t.text, maxw=name_w)
    if nb:
        gt.add("label", nb, None, False, meta={"text": d.last_text})
        gt.ink(nb)
        iy = nb[3] + t.px(4)
    hb = w_label(d, t, gt, None, ix, iy, name_w,
                 txt="@" + corpus._ascii_slug(person.split()[0]).lower()
                 if t.locale == "latin"
                 else world_email(t, person),
                 role="small", color=t.muted)
    handle_bottom = hb[3] if hb else iy + t.fs_sm

    # ---- action buttons (Follow / Message), right-aligned on the banner ----
    aby = ay + av // 2 + t.px(6)  # roughly aligned to lower banner band
    if aby + t.fs + t.px(22) > H - m:
        aby = handle_bottom + t.px(6)
    bx = W - m - t.px(8)
    acts = [("Follow", "primary"), ("Message", "secondary")]
    if random.random() < .5:
        acts = acts[:1]
    placed_bottom = aby
    for label, style in reversed(acts):
        bw0 = t.px(random.randint(90, 130))
        if bx - bw0 < ix + name_w + t.px(8):
            break
        bb = w_button(d, t, gt, None, bx - bw0, aby,
                      style=style,
                      txt=(label if t.locale == "latin" else None),
                      maxw=bw0, surround=sur)
        bx = bb[0] - t.px(8)
        placed_bottom = max(placed_bottom, bb[3])

    # ---- tab strip below the identity block ----
    ty = max(handle_bottom, placed_bottom) + t.px(10)
    if ty + t.px(36) > H - m:
        return
    ty = _profile_tabs(d, t, gt, m, W - m, ty, sur)
    ty += m

    # ---- two-column body: left about props, right content cards ----
    body_h = H - m - ty
    if body_h < t.px(80):
        return
    two_col = W >= t.px(640) and random.random() < .85
    if two_col:
        lw = min(int((W - 2 * m - t.gap) * random.uniform(.34, .42)),
                 t.px(360))
        lw = max(lw, t.px(240))
        lx0, lx1 = m, m + lw
        rx0, rx1 = lx1 + t.gap, W - m
        # left: about property grid (label:value rows) on bg
        if lx1 - lx0 >= t.px(200) and body_h >= t.px(100):
            w_propgrid(d, t, gt, (lx0, ty, lx1, H - m), surround=sur)
        else:
            card(d, t, gt, (lx0, ty, lx1, H - m), surround=sur)
        # right: a column of content cards (posts / activity feed)
        _profile_feed(d, t, gt, rx0, rx1, ty, H - m, sur)
    else:
        # single column: about grid then a content card stack
        half = ty + body_h // 2
        if W >= t.px(360) and body_h >= t.px(200):
            w_propgrid(d, t, gt, (m, ty, W - m, half - t.gap), surround=sur)
            _profile_feed(d, t, gt, m, W - m, half, H - m, sur)
        else:
            _profile_feed(d, t, gt, m, W - m, ty, H - m, sur)


_SR_TABS = {"latin": ("All", "Images", "News", "Videos", "Maps", "Shopping"),
            "cyrillic": ("Все", "Картинки", "Новости", "Видео", "Карты"),
            "greek": ("Όλα", "Εικόνες", "Ειδήσεις", "Βίντεο", "Χάρτες")}


def _sr_url(t) -> str:
    """A plausible green result-URL line built from the screen World's domain
    (so the same brand recurs), with an occasional path; falls back to the
    static URL bank. Pure text - registered as a borderless label by caller."""
    dom = t.world.get("email_domain") or "example.com"
    if random.random() < .35:
        return phrase(t, "url", 1)
    seg = words(t, random.randint(1, 2), cap=False).lower().replace(" ", "-")
    pre = random.choice(("", "www.", "docs.", "blog.", "support."))
    path = random.choice(("", "", f"/{seg}", f"/{seg}/overview",
                          f"/{random.randint(2019, 2026)}/{seg}"))
    return f"{pre}{dom}{path}"


def _sr_result(d, t, gt, par, x, y, w, surround):
    """One organic result: a borderless stack of three labels (accent title,
    muted/green URL line, grey snippet paragraph). All pure ink - no drawn
    boundary anywhere, so nothing gets border=True (rule 1/3). Returns the
    bottom y, or None if the title did not fit."""
    title_col = (t.accent if visible(t.accent, surround)
                 else t.text)  # blue-link color; guaranteed readable
    b = w_label(d, t, gt, par, x, y, w,
                txt=phrase(t, "heading", random.randint(2, 5)),
                role="heading", color=title_col)
    if b is None:
        return None
    yy = b[3] + t.px(2)
    # URL / breadcrumb line: classic green, but guarded against the surround
    # so it can never collapse into it (falls back to muted, always visible).
    green = hsl(135, .55, .35 if not t.dark else .55)
    url_col = green if visible(green, surround) else t.muted
    b = w_label(d, t, gt, par, x, yy, w, txt=_sr_url(t),
                role="small", color=url_col)
    yy = (b[3] + t.px(3)) if b else yy + t.px(4)
    # snippet: 1-2 wrapped grey lines of body text, each its own label/ink
    snip_col = t.muted if visible(t.muted, surround) else t.text
    for ln in paragraph_lines(t, t.font, w, random.randint(1, 3))[:2]:
        b = w_label(d, t, gt, par, x, yy, w, txt=ln, role="body",
                    color=snip_col)
        if b is None:
            break
        yy = b[3] + t.px(3)
    return yy


def compose_searchresults(d, t, gt, W, H, y0=0):
    """Web search-results page: a centered search input holding a query, a
    row of category tabs, a column of organic results (each a borderless
    title/URL/snippet stack), optional left filters panel + right knowledge
    card, and bottom pagination. Mostly borderless text; the only bordered
    elements are the search input, the optional panels and pagination, every
    one visibility-guarded against the page background."""
    if random.random() < .5:  # thin brand strip is common on results pages
        y0 = navbar(d, t, gt, W, y0)
    m = t.gap + 2
    pad = t.pad

    # ---- header band: centered search input + category tabs --------------
    bandw = min(W - 2 * m, t.px(random.randint(560, 760)))
    bx0 = (W - bandw) // 2
    hy = y0 + m + t.px(random.choice([10, 16, 22]))
    iw = min(bandw, t.px(random.randint(420, 640)))
    ix = bx0 + (bandw - iw) // 2
    qb = w_input(d, t, gt, None, ix, hy, iw, surround=t.bg,
                 style="outline", state="filled",
                 txt=phrase(t, "heading", random.randint(2, 4)))
    ty = qb[3] + t.px(10)

    # category tabs: ghost-text "button" hit targets, drawn as text links the
    # way result-page categories are. The box tightly bounds the drawn label
    # (small symmetric pad) so it round-trips from the content mask; the
    # active one adds a bottom accent indicator (a genuine per-side border,
    # guarded vs bg).
    tab_names = _SR_TABS.get(t.locale, _SR_TABS["latin"])
    ntabs = random.randint(3, min(5, len(tab_names)))
    active = random.randrange(ntabs)
    ind_vis = visible(t.accent, t.bg)
    uw = max(2, t.px(2))
    tx = bx0
    tymid = ty + t.px(4)
    for i in range(ntabs):
        s0 = tab_names[i]
        fnt = t.font_for(s0, "button")
        adv = int(fnt.getlength(s0, direction=t.direction(s0)))
        if tx + adv > bx0 + bandw:
            break
        is_active = i == active
        b = draw_text(d, t, tx, tymid, s0, "button",
                      t.accent if is_active else t.muted)
        if b is None:
            tx += adv + t.px(18)
            continue
        gt.ink(b)
        # box tightly bounds the drawn text so it round-trips from the
        # content mask exactly like a label; the active tab extends its box a
        # couple px lower to seat a genuine bottom-edge accent indicator.
        if is_active and ind_vis:
            tab = (b[0], b[1], b[2], b[3] + uw + t.px(1))
            d.rectangle((tab[0], tab[3] - uw, tab[2] - 1, tab[3] - 1),
                        fill=t.accent)
            gt.add("button", tab, None, False, (False, False, True, False),
                   meta={"text": s0})
        else:
            gt.add("button", b, None, False, meta={"text": s0})
        tx = b[2] + t.px(18)
    ty += t.fs + t.px(12)
    # baseline rule under the tab strip: free-standing chrome, NO GT (rule 3)
    rule_y = ty
    if visible(t.border, t.bg):
        d.line([(bx0, rule_y), (bx0 + bandw - 1, rule_y)], fill=t.border)
    content_top = rule_y + t.px(12)

    col_x0 = bx0
    col_x1 = bx0 + bandw

    # ---- optional left filters panel -------------------------------------
    if W >= t.px(1000) and random.random() < .45 and bx0 - t.gap - m >= t.px(150):
        fw = min(t.px(random.randint(150, 200)), bx0 - t.gap - m)
        fx0 = max(m, bx0 - fw - t.gap)
        frect = (fx0, content_top, fx0 + fw, H - m)
        fpid, fsur = _panel_paint(d, t, gt, frect, None, t.bg)
        fx, fy = fx0 + pad, content_top + pad
        fw_in = fw - 2 * pad
        if random.random() < .8:
            bb = w_label(d, t, gt, fpid, fx, fy, fw_in,
                         txt=phrase(t, "heading", random.randint(1, 2)),
                         role="bold")
            fy = (bb[3] + t.gap) if bb else fy
        for _ in range(random.randint(3, 6)):
            if fy + t.fs + t.px(22) > H - m - pad:
                break
            bb = w_check(d, t, gt, fpid, fx, fy, fw_in)
            fy = bb[3] + t.px(8)

    # ---- optional right knowledge panel ----------------------------------
    if W >= t.px(1000) and random.random() < .5 \
            and col_x1 + t.gap + t.px(230) <= W - m:
        kw = min(t.px(random.randint(230, 300)), W - m - col_x1 - t.gap)
        kx0 = min(col_x1 + t.gap + t.px(random.choice([0, 8, 16])),
                  W - m - kw)
        kh = min(H - m - content_top, t.px(random.randint(240, 380)))
        krect = (kx0, content_top, kx0 + kw, content_top + kh)
        kpid, ksur = _panel_paint(d, t, gt, krect, None, t.bg)
        kx, ky = kx0 + pad, content_top + pad
        kw_in = kw - 2 * pad
        if random.random() < .7 and ky + t.px(90) < content_top + kh:
            ih = min(t.px(random.randint(90, 140)),
                     content_top + kh - ky - t.px(60))
            w_image(d, t, gt, kpid, kx, ky, kw_in, ih, surround=ksur)
            ky += ih + t.gap
        bb = w_label(d, t, gt, kpid, kx, ky, kw_in,
                     txt=phrase(t, "heading", random.randint(1, 3)),
                     role="heading")
        ky = (bb[3] + t.px(4)) if bb else ky
        bb = w_label(d, t, gt, kpid, kx, ky, kw_in,
                     txt=t.world.get("org") or words(t, 2),
                     role="small", color=t.muted if visible(t.muted, ksur)
                     else t.text)
        ky = (bb[3] + t.px(6)) if bb else ky
        for ln in paragraph_lines(t, t.font, kw_in, random.randint(2, 4)):
            if ky + t.fs + t.px(6) > content_top + kh - pad:
                break
            bb = w_label(d, t, gt, kpid, kx, ky, kw_in, txt=ln,
                         color=t.muted if visible(t.muted, ksur) else t.text)
            if bb is None:
                break
            ky = bb[3] + t.px(4)

    # ---- organic results column ------------------------------------------
    rx = col_x0
    rw = min(col_x1 - col_x0, t.px(random.randint(420, 620)))
    ry = content_top
    bottom_lim = H - m - (t.fs + t.px(24))  # leave room for pagination
    nres = random.randint(6, 9)
    drawn = 0
    for _ in range(nres):
        if ry + 3 * t.fs + t.px(24) > bottom_lim:
            break
        nb = _sr_result(d, t, gt, None, rx, ry, rw, t.bg)
        if nb is None:
            break
        drawn += 1
        ry = nb + t.px(random.choice([16, 20, 26]))

    # ---- bottom pagination ------------------------------------------------
    if drawn and ry + t.fs + t.px(16) < H - m:
        w_pagination(d, t, gt, None, rx, ry + t.px(4),
                     min(rw, W - rx - m), surround=t.bg)


# archetype -> natural corpus domains: the provisional World domain sampled
# in Theme.__init__ is re-rolled toward these with p .5 (EN screens only;
# RU/EL use the localized generic corpus). Applied in gen_screen right after
# the archetype draw and BEFORE anything textual is painted.
_DOMAIN_AFFINITY = {"chat": ("social_chat",),
                    "filemgr": ("dev_tools",),
                    "editor": ("dev_tools",),
                    "terminal": ("dev_tools",),
                    "grid": ("ecommerce", "media_streaming"),
                    "spreadsheet": ("finance_invoicing", "analytics"),
                    "mapapp": ("logistics",),
                    "conference": ("social_chat",),
                    "social": ("social_chat",),
                    "notesapp": ("project_mgmt",),
                    "codereview": ("dev_tools",),
                    "dbconsole": ("dev_tools",),
                    "helpdesk": ("crm_sales", "project_mgmt"),
                    "slides": ("project_mgmt",),
                    "gantt": ("project_mgmt",),
                    "profilepage": ("social_chat", "hr_people")}


def _apply_domain_affinity(t, name: str) -> None:
    doms = _DOMAIN_AFFINITY.get(name)
    if doms and t.locale == "latin" and random.random() < .5:
        t.world = corpus.sample_world(t.locale, domain=random.choice(doms))


ARCHETYPES = [("dashboard", compose_dashboard, .30),
              ("centered", compose_centered, .055),
              ("settings", compose_settings, .055),
              ("table", compose_table_page, .05),
              ("sparse", compose_sparse, .035),
              ("chat", compose_chat, .045),
              ("grid", compose_grid, .055),
              ("editor", compose_editor, .04),
              ("kanban", compose_kanban, .035),
              ("calendar", compose_calendar, .035),
              ("player", compose_player, .035),
              ("landing", compose_landing, .06),
              ("email", compose_email, .06),
              ("wizard", compose_wizard, .05),
              ("filemgr", compose_filemgr, .05),
              ("terminal", compose_terminal, .04),
              ("spreadsheet", compose_spreadsheet, .04),
              ("mapapp", compose_mapapp, .04),
              ("conference", compose_conference, .04),
              ("social", compose_social, .04),
              ("notesapp", compose_notesapp, .04),
              ("codereview", compose_codereview, .04),
              ("dbconsole", compose_dbconsole, .04),
              ("helpdesk", compose_helpdesk, .04),
              ("slides", compose_slides, .04),
              ("gantt", compose_gantt, .04),
              ("profilepage", compose_profilepage, .04),
              ("searchresults", compose_searchresults, .04)]
ARCH_FN = {n: f for n, f, _ in ARCHETYPES}

# ------------------------------------------------------------- provenance ---
# Bumped whenever the recorded annotation SCHEMA changes (not the pixels).
# v1 = id/cls/box/parent/border/sides/meta + content (the released sdata-v1
# sidecars). v2 (this round) adds per-element `source_role` and a screen-level
# `provenance` block; both are additive and sidecar-only.
SIDECAR_SCHEMA_VERSION = 2
GENERATOR_VERSION = "tinydet-sdata-r1"
try:                       # content hash of this generator source (no git dep)
    CONFIG_HASH = hashlib.sha256(
        open(__file__, "rb").read()).hexdigest()[:12]
except OSError:
    CONFIG_HASH = "unknown"


def screen_provenance(t) -> dict:
    """Screen-level provenance read off a rendered Theme (SIDECAR-ONLY; never
    affects pixels). Every field is a choice the generator already made; this
    just records it. Robust to Themes that predate the new attributes."""
    fam = getattr(t, "family", None)
    font_family = None
    if fam:
        try:                               # FONT_POOL entry = (regular, bold)
            import os
            font_family = os.path.basename(fam[0])
        except Exception:
            font_family = str(fam)
    world = getattr(t, "world", None)
    domain = world.get("domain") if isinstance(world, dict) else None
    return dict(
        schema_version=SIDECAR_SCHEMA_VERSION,
        generator_version=GENERATOR_VERSION,
        config_hash=CONFIG_HASH,
        archetype=getattr(t, "archetype", None),
        theme_tone=getattr(t, "tone", None),
        era=getattr(t, "era", None),
        font_family=font_family,
        writing_system=getattr(t, "locale", None),
        display_scale=getattr(t, "scale", None),
        window_chrome=getattr(t, "window_chrome", None),
        content_domain=domain,
        capture_nuisance=getattr(t, "nuisance", None),
    )


# ------------------------------------------------------------- degradation --
def _jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q, subsampling=2)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def degrade(img, record=None):
    """Capture-pipeline nuisances. All ops are pixel-aligned and
    geometry-preserving (no rescale/rotate/warp anywhere): boxes computed at
    render time remain exact. Deterministic under the screen's seed.

    ``record`` (optional) is a list into which each applied op + its sampled
    parameters are appended, for SIDECAR-ONLY provenance. Recording does not
    consume any randomness of its own, so pixels are byte-identical whether or
    not a record list is passed."""
    if random.random() < .30:
        b = random.uniform(.95, 1.05)
        c = random.uniform(.95, 1.05)
        img = ImageEnhance.Brightness(img).enhance(b)
        img = ImageEnhance.Contrast(img).enhance(c)
        if record is not None:
            record.append({"op": "brightness_contrast", "brightness": round(b, 4),
                           "contrast": round(c, 4)})
    if random.random() < .15:
        g = random.uniform(.9, 1.1)
        lut = [min(255, int(round(255 * (i / 255) ** g))) for i in range(256)]
        img = img.point(lut * 3)
        if record is not None:
            record.append({"op": "gamma", "gamma": round(g, 4)})
    if random.random() < .40:
        q1 = random.randint(55, 95)
        img = _jpeg(img, q1)
        q2 = None
        if random.random() < .12:  # screenshot-of-screenshot
            q2 = random.randint(50, 90)
            img = _jpeg(img, q2)
        if record is not None:
            record.append({"op": "jpeg", "quality": q1, "double_quality": q2})
    if random.random() < .08:
        import numpy as np
        # draw order preserved EXACTLY (getrandbits then uniform) so noise
        # pixels stay byte-identical to the pre-record code path (PD2)
        rng = np.random.default_rng(random.getrandbits(32))
        sigma = random.uniform(.5, 2.0)
        a = np.asarray(img, np.int16) + rng.normal(
            0, sigma, (img.height, img.width, 3))
        img = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
        if record is not None:
            record.append({"op": "gaussian_noise", "sigma": round(sigma, 4)})
    return img


# ------------------------------------------------------------- entry point --
def gen_screen(W: int = 1280, H: int = 800, seed: int | None = None,
               force_dark: bool | None = None, scale: float = 1.0,
               nuisance: bool = False, archetype: str | None = None,
               era: str | None = None):
    """Render one synthetic screen. Returns ``(PIL.Image, GT, Theme)``.

    W and H should be multiples of 16 so the model's pyramid divides evenly.
    ``scale`` re-renders at another DPI (all metrics multiplied - never a
    resample). ``nuisance`` applies capture degradations (JPEG etc.) after
    GT is fixed; keep it off for demos/tests that inspect clean pixels.
    ``era`` forces 'legacy'/'modern' (sampled at .15/.85 when None).
    """
    if seed is not None:
        random.seed(seed)
    t = Theme(force_dark, scale, era)
    img = Image.new("RGB", (W, H), t.bg)
    d = ImageDraw.Draw(img)
    d.img = img  # AA sprites and gradients paste through the draw handle
    gt = GT()
    name = archetype or random.choices([n for n, _, _ in ARCHETYPES],
                                       [w for _, _, w in ARCHETYPES])[0]
    t.archetype = name          # sidecar-only provenance (no pixel effect)
    t.window_chrome = None      # set by window_chrome() when it draws
    t.nuisance = None
    # archetype/domain affinity: re-roll the provisional World toward the
    # archetype's natural corpus domain BEFORE any text is drawn (this
    # consumes draws from the global stream - Round 5 random-order change)
    _apply_domain_affinity(t, name)
    # window-chrome wrapper: OS title bar / browser chrome is drawn FIRST;
    # the archetype renders into the remaining region below it
    y0 = (window_chrome(d, t, gt, W, H)
          if (random.random() < .15 and H >= t.px(300)) else 0)
    ARCH_FN[name](d, t, gt, W, H, y0)
    if nuisance:
        rec = []
        img = degrade(img, rec)
        t.nuisance = rec        # list of applied ops (possibly empty)
    return img, gt, t
